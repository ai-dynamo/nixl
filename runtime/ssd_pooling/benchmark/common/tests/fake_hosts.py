# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake hosts (sysfs/proc trees) for the discovery and planning tests.

Each host is a small spec (RDMA devices with their GID tables, netdev IPv6 addresses,
mountinfo); `make_host_tree(root, name)` writes it as the files discover.py reads
(`sys/class/infiniband`, `proc/net/if_inet6`, `proc/self/mountinfo`) and returns the
tree's path. `host_document` adds what `discover.py host` would print (the planners'
input). Debugging: `python fake_hosts.py OUTDIR [host ...]`; `python fake_hosts.py --docs
OUTDIR [host ...]` writes OUTDIR/<host>.json host documents (dry runs of the orchestrators).
"""

from __future__ import annotations

import ipaddress
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import discover  # noqa: E402

V1 = "IB/RoCE v1"
V2 = "RoCE v2"
NGIDS = 8  # size of every GID table; unused entries read as the zero GID
ETH = "Ethernet"
NDR = "400 Gb/sec (4X NDR)"
HDR = "200 Gb/sec (4X HDR)"
ACTIVE = "4: ACTIVE"
DOWN = "1: DOWN"


@dataclass
class Gid:
    addr: str  # any IPv6 notation; written exploded (aaaa:bbbb:...)
    type: str
    ndev: str


def roce(addr: str, ndev: str) -> List[Gid]:
    """The two table entries (RoCE v1 and v2) the kernel creates per address."""
    return [Gid(addr, V1, ndev), Gid(addr, V2, ndev)]


@dataclass
class RdmaDev:
    name: str
    numa: int
    link_layer: str = ETH
    rate: str = NDR
    state: str = ACTIVE
    gids: List[Gid] = field(default_factory=list)  # attributed entries, from index 0


@dataclass
class Inet6:
    """One /proc/net/if_inet6 line."""

    addr: str
    ifindex: int
    dev: str
    scope: str = "00"  # hex: 00 global, 20 link-local, 10 host
    prefix: str = "40"  # hex prefix length

    def line(self) -> str:
        a = ipaddress.IPv6Address(self.addr).packed.hex()
        return "%s %02x %s %s 80 %s" % (
            a,
            self.ifindex,
            self.prefix,
            self.scope,
            self.dev,
        )


@dataclass
class Host:
    rdma: List[RdmaDev]
    inet6: List[Inet6]


MOUNTINFO = [
    "30 1 8:1 / / rw - ext4 /dev/sda1 rw",
    "40 30 259:1 / /mnt/nvme0 rw,relatime - ext4 /dev/nvme0n1 rw",
    "41 30 259:3 / /mnt/nvme1 rw,relatime - xfs /dev/nvme1n1 rw",
]


def _ll(dev: str, ifindex: int, last: str) -> Inet6:
    return Inet6("fe80::" + last, ifindex, dev, scope="20")


HOSTS: Dict[str, Host] = {
    # Two active RoCE NICs on numa 1 (v6 link-local + global, v4-mapped), one down, one IB.
    "host_a": Host(
        rdma=[
            RdmaDev(
                "mlx5_0",
                1,
                gids=roce("fe80::1", "ens1f0")
                + roce("2620:0:a::10", "ens1f0")
                + roce("::ffff:10.1.0.10", "ens1f0"),
            ),
            RdmaDev(
                "mlx5_1",
                1,
                gids=roce("fe80::2", "ens1f1")
                + roce("fd00:1::10", "ens1f1")
                + roce("2620:0:b::10", "ens1f1")
                + roce("::ffff:10.2.0.10", "ens1f1"),
            ),
            RdmaDev("mlx5_2", 0, state=DOWN),
            RdmaDev("mlx5_3", 0, link_layer="InfiniBand", rate=HDR),
        ],
        inet6=[
            _ll("ens1f0", 2, "1"),
            Inet6("2620:0:a::10", 2, "ens1f0"),
            _ll("ens1f1", 3, "2"),
            Inet6("2620:0:b::10", 3, "ens1f1"),
            Inet6("::1", 1, "lo", scope="10", prefix="80"),
        ],
    ),
    # Subnets crossed relative to host_a (2620:0:b on its f0 NIC's peer, etc.).
    "host_b": Host(
        rdma=[
            RdmaDev(
                "mlx5_0",
                0,
                gids=roce("fe80::a", "ens5f0")
                + roce("2620:0:b::20", "ens5f0")
                + roce("::ffff:10.2.0.20", "ens5f0"),
            ),
            RdmaDev(
                "mlx5_1",
                0,
                gids=roce("fe80::b", "ens5f1")
                + roce("2620:0:a::20", "ens5f1")
                + roce("::ffff:10.1.0.20", "ens5f1"),
            ),
        ],
        inet6=[
            _ll("ens5f0", 2, "a"),
            Inet6("2620:0:b::20", 2, "ens5f0"),
            _ll("ens5f1", 3, "b"),
            Inet6("2620:0:a::20", 3, "ens5f1"),
        ],
    ),
    # One NIC, IPv4 only (plus link-local).
    "host_c": Host(
        rdma=[
            RdmaDev(
                "mlx5_0",
                0,
                gids=roce("fe80::c", "ens7") + roce("::ffff:10.1.0.30", "ens7"),
            )
        ],
        inet6=[_ll("ens7", 2, "c")],
    ),
}


def _exploded(addr: str) -> str:
    """aaaa:bbbb:... (8 groups of 4 hex digits; v4-mapped as hex too)."""
    h = ipaddress.IPv6Address(addr).packed.hex()
    return ":".join(h[i : i + 4] for i in range(0, 32, 4))


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text + "\n")


def make_host_tree(root: str, name: str) -> str:
    """Write host `name`'s sysfs/proc tree under root/name and return that path."""
    host = HOSTS[name]
    top = os.path.join(root, name)
    _write(
        os.path.join(top, "proc/net/if_inet6"),
        "\n".join(i.line() for i in host.inet6),
    )
    _write(os.path.join(top, "proc/self/mountinfo"), "\n".join(MOUNTINFO))
    for dev in host.rdma:
        d = os.path.join(top, "sys/class/infiniband", dev.name)
        port = os.path.join(d, "ports/1")
        _write(os.path.join(d, "device/numa_node"), str(dev.numa))
        _write(os.path.join(port, "link_layer"), dev.link_layer)
        _write(os.path.join(port, "rate"), dev.rate)
        _write(os.path.join(port, "state"), dev.state)
        for sub in ("gid_attrs/types", "gid_attrs/ndevs"):
            os.makedirs(os.path.join(port, sub), exist_ok=True)  # empty if no gids
        for i in range(NGIDS):
            g: Optional[Gid] = dev.gids[i] if i < len(dev.gids) else None
            addr = g.addr if g else "::"
            _write(
                os.path.join(port, "gids", str(i)),
                _exploded(addr),
            )
            if g:
                _write(os.path.join(port, "gid_attrs/types", str(i)), g.type)
                _write(os.path.join(port, "gid_attrs/ndevs", str(i)), g.ndev)
    return top


def make_all(root: str) -> Dict[str, str]:
    """All hosts under root; {name: tree path}."""
    return {n: make_host_tree(root, n) for n in HOSTS}


def host_document(
    root: str,
    name: str,
    storage: Sequence[str] = ("/mnt/nvme0", "/mnt/nvme1", "/mnt/nvme2"),
    numa: int = 0,
) -> Dict[str, Any]:
    """The `discover.py host` document of fake host `name` (tree written under root)."""
    top = make_host_tree(root, name)
    return {
        "hostname": name,
        "kernel": "6.8.0-fake",
        "cpus": 128,
        "mem_total_gib": 1007.5,
        "rdma": discover.discover_rdma(
            top + "/sys/class/infiniband", top + "/proc/net/if_inet6"
        ),
        "storage": [
            {
                "dir": d,
                "exists": True,
                "writable": True,
                "free_bytes": 2 * 2**40,
                "fstype": "xfs",
                "source": "/dev/nvme0n1",
                "numa": numa,
            }
            for d in storage
        ],
    }


if __name__ == "__main__":
    args = sys.argv[1:]
    docs = bool(args) and args[0] == "--docs"
    if docs:
        args = args[1:]
    if not args:
        sys.exit(
            "usage: fake_hosts.py [--docs] OUTDIR [host ...]  (hosts: %s)"
            % " ".join(HOSTS)
        )
    for n in args[1:] or list(HOSTS):
        if docs:
            os.makedirs(args[0], exist_ok=True)
            path = os.path.join(args[0], n + ".json")
            with open(path, "w") as f:
                json.dump(host_document(args[0], n), f, indent=1)
            print(path)
        else:
            print(make_host_tree(args[0], n))
