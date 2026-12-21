#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host discovery and RDMA pairing shared by the benchmarks (see benchmark/common/README.md).

Host side (runs in the container on each benchmark host, stdlib only):

  discover.py host --storage "/mnt/nvme0 /mnt/nvme1"
      One JSON document: hostname, kernel, CPUs, memory, NUMA nodes, THP, ACTIVE RoCE ports
      with their GIDs (type, family, address, netdev, IPv6 addresses of the netdev), and per
      storage directory: existence, free space, writability, filesystem, NUMA node of the disk.

Control-host side (two such documents -> a pairing):

  discover.py pair --a A.json --b B.json [--family auto|ipv6|ipv4] [--pairs a0:b0,a1:b1]
      JSON list of device pairs with family, GID index and address of both ends. `auto`
      prefers a common global IPv6 RoCE v2 GID and falls back to IPv4-mapped GIDs.

The functions are importable (`import discover`); the paths they read from are parameters so
tests can run them on fake (generated) sysfs/proc trees. Python >= 3.8 compatible at runtime.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shutil
import sys
from typing import Any, Dict, List, Optional

SYS_IB = "/sys/class/infiniband"
PROC_INET6 = "/proc/net/if_inet6"
PROC_MOUNTINFO = "/proc/self/mountinfo"
SYS_NODE = "/sys/devices/system/node"
SYS_THP = "/sys/kernel/mm/transparent_hugepage/enabled"
PROC_MEMINFO = "/proc/meminfo"


def read(path: str, default: str = "") -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def to_int(text: str, default: int = -1) -> int:
    try:
        return int(text)
    except ValueError:
        return default


def classify_gid(raw: str) -> dict[str, Any] | None:
    """Describe one sysfs GID string; None for the all-zero GID."""
    try:
        addr = ipaddress.IPv6Address(raw)
    except ValueError:
        return None
    if int(addr) == 0:
        return None
    if addr.ipv4_mapped is not None:
        return {"kind": "ipv4", "addr": str(addr.ipv4_mapped)}
    if addr.is_link_local:
        return {"kind": "linklocal", "addr": str(addr)}
    if addr.is_loopback or addr.is_multicast:
        return None
    return {"kind": "ipv6", "addr": str(addr), "ula": addr.is_private}


def netdev_ipv6(path: str = PROC_INET6) -> dict[str, list[dict[str, Any]]]:
    """IPv6 addresses per netdev from /proc/net/if_inet6."""
    result: dict[str, list[dict[str, Any]]] = {}
    for line in read(path).splitlines():
        fields = line.split()
        if len(fields) < 6:
            continue
        raw, _idx, plen, scope, _flags, name = fields[:6]
        addr = str(ipaddress.IPv6Address(int(raw, 16)))
        scopes = {"00": "global", "10": "host", "20": "link", "05": "site"}
        result.setdefault(name, []).append(
            {"addr": addr, "prefix": int(plen, 16), "scope": scopes.get(scope, scope)}
        )
    return result


def discover_rdma(
    sys_ib: str = SYS_IB, inet6: str = PROC_INET6
) -> list[dict[str, Any]]:
    """RDMA devices with their ports and (ACTIVE Ethernet ports only) GIDs."""
    devices: list[dict[str, Any]] = []
    v6 = netdev_ipv6(inet6)
    if not os.path.isdir(sys_ib):
        return devices
    for dev in sorted(os.listdir(sys_ib)):
        base = os.path.join(sys_ib, dev)
        entry: dict[str, Any] = {
            "name": dev,
            "numa": to_int(read(base + "/device/numa_node")),
            "ports": [],
        }
        ports_dir = base + "/ports"
        for port in sorted(os.listdir(ports_dir), key=lambda p: to_int(p)):
            pdir = os.path.join(ports_dir, port)
            state = read(pdir + "/state")
            link = read(pdir + "/link_layer")
            info: dict[str, Any] = {
                "port": to_int(port),
                "state": state,
                "active": "ACTIVE" in state,
                "link_layer": link,
                "rate": read(pdir + "/rate"),
                "gids": [],
            }
            if info["active"] and link == "Ethernet":
                for name in sorted(os.listdir(pdir + "/gids"), key=lambda p: to_int(p)):
                    gtype = read(pdir + "/gid_attrs/types/" + name)
                    cls = classify_gid(read(pdir + "/gids/" + name))
                    if cls is None:
                        continue
                    cls.update(
                        index=to_int(name),
                        type=gtype,
                        netdev=read(pdir + "/gid_attrs/ndevs/" + name),
                    )
                    info["gids"].append(cls)
                nets = {g["netdev"] for g in info["gids"] if g["netdev"]}
                info["netdev_ipv6"] = {n: v6.get(n, []) for n in sorted(nets)}
            entry["ports"].append(info)
        devices.append(entry)
    return devices


def pid_alive(pid: int, proc: str = "/proc") -> bool:
    """True while the process runs; False once it exited, also if it is an unreaped zombie
    (`os.kill(pid, 0)` succeeds on zombies, e.g. under a PID 1 that never reaps)."""
    if pid <= 0:
        return False
    stat = read(f"{proc}/{pid}/stat")
    if stat:  # "pid (comm) S ..."; comm may contain spaces/parentheses
        state = stat.rpartition(")")[2].split()[:1]
        return state != ["Z"] and state != ["X"]
    if os.path.isdir(proc):  # /proc is there but has no such process
        return False
    try:  # no /proc at all: signal probe
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def mountinfo_for(path: str, mountinfo: str = PROC_MOUNTINFO) -> dict[str, str]:
    best: dict[str, str] = {}
    real = os.path.realpath(path)
    for line in read(mountinfo).splitlines():
        fields = line.split()
        if len(fields) < 10 or "-" not in fields:
            continue
        mnt = fields[4].replace("\\040", " ")
        if real == mnt or real.startswith(mnt.rstrip("/") + "/"):
            if len(mnt) >= len(best.get("mount", "")):
                sep = fields.index("-")
                best = {
                    "mount": mnt,
                    "majmin": fields[2],
                    "fstype": fields[sep + 1],
                    "source": fields[sep + 2],
                }
    return best


def numa_of_sysfs(path: str, depth: int = 0) -> int:
    """NUMA node of a block device: walk up the sysfs tree to the PCI device."""
    cur = os.path.realpath(path)
    while cur.startswith("/sys/") and len(cur) > 5:
        for cand in (cur + "/numa_node", cur + "/device/numa_node"):
            value = to_int(read(cand))
            if value >= 0:
                return value
        cur = os.path.dirname(cur)
    if depth < 3:  # device-mapper / md: look at the slaves
        for slave in (
            sorted(os.listdir(path + "/slaves"))
            if os.path.isdir(path + "/slaves")
            else []
        ):
            value = numa_of_sysfs(os.path.join(path, "slaves", slave), depth + 1)
            if value >= 0:
                return value
    return -1


def discover_storage(
    dirs: list[str],
    mountinfo: str = PROC_MOUNTINFO,
    sys_dev_block: str = "/sys/dev/block",
) -> list[dict[str, Any]]:
    result = []
    for d in dirs:
        entry: dict[str, Any] = {"dir": d, "exists": os.path.isdir(d)}
        if entry["exists"]:
            st = os.statvfs(d)
            entry["free_bytes"] = st.f_bavail * st.f_frsize
            entry["writable"] = os.access(d, os.W_OK)
            mi = mountinfo_for(d, mountinfo)
            entry["fstype"] = mi.get("fstype", "")
            entry["source"] = mi.get("source", "")
            numa = -1
            sysdev = sys_dev_block + "/" + mi.get("majmin", "x")
            if os.path.exists(sysdev):
                numa = numa_of_sysfs(sysdev)
            entry["numa"] = numa
        result.append(entry)
    return result


def discover_host(storage_dirs: list[str]) -> dict[str, Any]:
    """The `host` document (see the module docstring)."""
    nodes = []
    for name in sorted(os.listdir(SYS_NODE)) if os.path.isdir(SYS_NODE) else []:
        if re.fullmatch(r"node\d+", name):
            nodes.append(
                {"id": int(name[4:]), "cpulist": read(f"{SYS_NODE}/{name}/cpulist")}
            )
    mem = re.search(r"MemTotal:\s+(\d+) kB", read(PROC_MEMINFO))
    return {
        "hostname": os.uname().nodename,
        "kernel": os.uname().release,
        "cpus": os.cpu_count(),
        "mem_total_gib": round(int(mem.group(1)) / 2**20, 1) if mem else None,
        "numa_nodes": nodes,
        "thp": read(SYS_THP),
        "rdma": discover_rdma(),
        "storage": discover_storage(storage_dirs),
        "tools": {
            t: shutil.which(t) for t in ("fio", "ib_write_bw", "numactl", "ibv_devinfo")
        },
    }


# ------------------------------------------------------------------------------------
# pairing / address selection (control-host side)
# ------------------------------------------------------------------------------------
def subnet(addr: str) -> str:
    """/64 (IPv6) or /24 (IPv4) network of an address; equal subnets are paired first."""
    ip = ipaddress.ip_address(addr)
    plen = 64 if ip.version == 6 else 24
    return str(ipaddress.ip_network(f"{addr}/{plen}", strict=False))


def bracket(addr: str) -> str:
    """URL form of an address: IPv6 literals in brackets."""
    return f"[{addr}]" if ":" in addr else addr


def options_for(port: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Best RoCE v2 GID per address family of one port (global IPv6 before ULA)."""
    best: Dict[str, Dict[str, Any]] = {}
    for g in port["gids"]:
        if g.get("type") != "RoCE v2" or g["kind"] not in ("ipv6", "ipv4"):
            continue
        cur = best.get(g["kind"])
        rank = (g.get("ula", False), g["index"])
        if cur is None or rank < (cur.get("ula", False), cur["index"]):
            best[g["kind"]] = g
    return best


def candidates(disc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Usable ports of a `host` document: ACTIVE, Ethernet, with a RoCE v2 IPv6/IPv4 GID."""
    result = []
    for dev in disc["rdma"]:
        for port in dev["ports"]:
            if not port["active"] or port["link_layer"] != "Ethernet":
                continue
            opts = options_for(port)
            if opts:
                result.append(
                    {
                        "dev": dev["name"],
                        "port": port["port"],
                        "numa": dev["numa"],
                        "opts": opts,
                    }
                )
    return result


def choose_family(a: Dict[str, Any], b: Dict[str, Any], want: str) -> Optional[str]:
    """Address family usable on both ports: auto = IPv6 first, then IPv4."""
    order = {"auto": ["ipv6", "ipv4"], "ipv6": ["ipv6"], "ipv4": ["ipv4"]}[want]
    for fam in order:
        if fam in a["opts"] and fam in b["opts"]:
            return fam
    return None


def make_pair(a: Dict[str, Any], b: Dict[str, Any], fam: str) -> Dict[str, Any]:
    ga, gb = a["opts"][fam], b["opts"][fam]
    return {
        "family": fam,
        "a_dev": a["dev"],
        "a_port": a["port"],
        "a_gid": ga["index"],
        "a_addr": ga["addr"],
        "a_netdev": ga["netdev"],
        "a_numa": a["numa"],
        "b_dev": b["dev"],
        "b_port": b["port"],
        "b_gid": gb["index"],
        "b_addr": gb["addr"],
        "b_netdev": gb["netdev"],
        "b_numa": b["numa"],
    }


class PairError(Exception):
    """Explicit pairs that cannot be satisfied."""


def pair_devices(
    da: Dict[str, Any],
    db: Dict[str, Any],
    want: str = "auto",
    explicit: str = "",
    max_pairs: int = 8,
) -> List[Dict[str, Any]]:
    """Pair the RDMA ports of host A with those of host B.

    `explicit` ("mlx5_2:mlx5_0,mlx5_3:mlx5_1", A:B) is taken literally (PairError if a port
    is unusable or has no common `want` family). Otherwise every usable A port gets a B port
    on the same subnet if there is one, else any B port with a common family; every B port
    is used once.
    """
    ca, cb = candidates(da), candidates(db)
    pairs: List[Dict[str, Any]] = []
    if explicit:
        for item in explicit.replace(" ", ",").split(","):
            if not item:
                continue
            na, _, nb = item.partition(":")
            a = next((c for c in ca if c["dev"] == na), None)
            b = next((c for c in cb if c["dev"] == nb), None)
            if a is None or b is None:
                raise PairError(
                    f"pair {item}: device not active/usable ({na} on A, {nb} on B)"
                )
            fam = choose_family(a, b, want)
            if fam is None:
                raise PairError(f"pair {item}: no common {want} RoCE v2 GID")
            pairs.append(make_pair(a, b, fam))
        return pairs
    free_b = list(cb)
    for a in ca:
        found: Optional[Dict[str, Any]] = None
        found_fam = ""
        for b in free_b:  # same subnet first
            fam = choose_family(a, b, want)
            if fam and subnet(a["opts"][fam]["addr"]) == subnet(b["opts"][fam]["addr"]):
                found, found_fam = b, fam
                break
        if found is None:
            for b in free_b:
                fam = choose_family(a, b, want)
                if fam:
                    found, found_fam = b, fam
                    break
        if found is not None:
            free_b.remove(found)
            pairs.append(make_pair(a, found, found_fam))
    return pairs[:max_pairs]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("host")
    s.add_argument("--storage", default="", help="space separated storage dirs")
    s = sub.add_parser("pair")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s.add_argument("--family", default="auto", choices=["auto", "ipv6", "ipv4"])
    s.add_argument("--pairs", default="")
    s.add_argument("--max-pairs", type=int, default=8)
    args = p.parse_args(argv)
    if args.cmd == "host":
        print(json.dumps(discover_host([d for d in args.storage.split() if d])))
        return 0
    with open(args.a) as fa, open(args.b) as fb:
        da, db = json.load(fa), json.load(fb)
    try:
        pairs = pair_devices(da, db, args.family, args.pairs, args.max_pairs)
    except PairError as error:
        print(f"discover: ERROR: {error}", file=sys.stderr)
        return 1
    print(json.dumps(pairs, indent=1))
    return 0 if pairs else 1


if __name__ == "__main__":
    sys.exit(main())
