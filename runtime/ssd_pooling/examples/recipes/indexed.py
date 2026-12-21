# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recipe "indexed" (see fern/docs/pages/user-guide/nixl-ssd-pooling/recipes/indexed.md).

The client owns the placement; SsdPooling only moves bytes:

- etcd does peer discovery only. There is no key lookup and no reclaimer.
- The client keeps its own index (key, owner) and passes the owner as a hint.
- The client reads disk_capacity, stores on the emptiest agent, and deletes its oldest keys
  itself when that agent is too full.

Two processes (a storage node and the client; the names must differ):

    python indexed.py --name b --count 0   # terminal 1: stores nothing, only serves
    python indexed.py --name a --peers 1   # terminal 2: the client

Other flags: --etcd URL (default http://127.0.0.1:2379) and --count N (default 40).
"""

import argparse
import ctypes
import math
import sys
import time

from nixl.ssd_pooling import Agent

SIZE = 64 << 10  # bytes of every value
FULL = 0.75  # delete when a store would fill a disk beyond this fraction

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="indexed")
parser.add_argument("--etcd", default="http://127.0.0.1:2379")
parser.add_argument("--count", type=int, default=40)
parser.add_argument("--peers", type=int, default=0)
args = parser.parse_args()

# The "indexed" configuration. The disk is small (1 MiB, about 16 values) to make it fill up.
agent = Agent(
    {
        "name": args.name,
        # Which agents exist and how to reach them (get_peers, disk_capacity).
        "peer_discovery_method": {"type": "etcd", "hosts": [args.etcd]},
        # No key_lookup_method: the client knows the owner of every key.
        # No reclaimer: a key leaves only through batch_delete.
        "eviction_policy": {"type": "NONE"},
        "disks": [
            {
                "path": f"/tmp/ssd_pooling-{args.name}.bin",
                "create": True,
                "capacity_bytes": 1 << 20,
                "unit_bytes": 4096,
            }
        ],
    }
)

# One buffer for all transfers, registered once before any I/O.
buffer = ctypes.create_string_buffer(SIZE)
address = ctypes.addressof(buffer)
agent.register_memory([(address, SIZE, 0)])


def value(n):
    return (b"%d-" % n * SIZE)[:SIZE]


def key(n, owner):  # the owner is the only hint
    return {
        "key": b"key-%d" % n,
        "namespace": "recipe",
        "buffer": (address, SIZE, 0),
        "location_hints": [owner],
    }


def run(handle):
    """Wait for a batch and return its results: [((namespace, key), {status, owner})]."""
    while agent.poll(handle) == "IN_PROG":
        time.sleep(0.001)
    objects = agent.get_results(handle)["objects"]
    agent.release(handle)
    return objects


# Wait until the wanted number of peers is connected.
while sum(p["state"] == "connected" for p in agent.get_peers().values()) < args.peers:
    time.sleep(0.1)

# The client's index: (key number, owner), oldest key first.
index: list[tuple[int, str]] = []

for n in range(args.count):
    # Disk space of this agent and its peers: bytes in use and capacity per agent.
    space = {}
    for peer, entry in agent.disk_capacity().items():
        if not entry["reachable"]:  # unknown space is not free space: skip
            continue
        disks = [d for d in entry["disks"] if d["status"] == "ok"]
        busy = sum(d["used_bytes"] + d["reserved_bytes"] for d in disks)
        capacity = sum(d["capacity_bytes"] for d in disks)
        if capacity:
            space[peer] = (busy, capacity)
    owner = min(space, key=lambda peer: space[peer][0] / space[peer][1])  # the emptiest

    # One more value would fill that disk too much: delete its oldest keys first.
    busy, capacity = space[owner]
    excess = busy + SIZE - FULL * capacity
    if excess > 0:
        oldest = [k for k, o in index if o == owner][: math.ceil(excess / SIZE)]
        results = run(agent.batch_delete([key(k, owner) for k in oldest]))
        assert all(
            r["status"] != "ERROR" for _, r in results
        ), results  # NOT_FOUND is fine
        index = [(k, o) for k, o in index if k not in oldest]
        print(f"DEL {oldest} on {owner}")

    # Store on the chosen agent and remember where the key went.
    ctypes.memmove(address, value(n), SIZE)
    _, result = run(agent.batch_store([key(n, owner)]))[0]
    assert result["status"] == "SUCCESS", result
    index.append((n, result["owner"]))
    print(f"SET key-{n} -> {result['owner']}")

# Read everything that is left, with the owner from the index as the only hint.
for n, owner in index:
    ctypes.memset(address, 0, SIZE)
    _, result = run(agent.batch_load([key(n, owner)]))[0]
    assert result["status"] == "SUCCESS", result
    assert ctypes.string_at(address, SIZE) == value(n), f"wrong value of key-{n}"
    print(f"GET key-{n} <- {result['owner']}")

print("serving; close stdin (Ctrl-D) to stop")
sys.stdin.read()
agent.close()
