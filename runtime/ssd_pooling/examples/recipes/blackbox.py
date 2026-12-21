# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recipe "blackbox" (see fern/docs/pages/user-guide/nixl-ssd-pooling/recipes/blackbox.md).

This is how we roll for SGLang HiCache: the application treats SsdPooling as a blackbox. It stores
and loads keys and never names an owner.

- etcd does peer discovery AND key lookup, so a load without hints finds the owner.
- The reclaimer is on (LRU): a full disk makes room instead of failing the store.

One process stores and loads. Or two (the names must differ):

    python blackbox.py --role store --name writer   # terminal 1: stores, then serves
    python blackbox.py --role load --name reader    # terminal 2: loads from writer

Other flags: --etcd URL (default http://127.0.0.1:2379) and --count N (default 4).
"""

import argparse
import ctypes
import sys
import time

from nixl.ssd_pooling import Agent

SIZE = 64 << 10  # bytes of every value

parser = argparse.ArgumentParser()
parser.add_argument("--role", choices=["both", "store", "load"], default="both")
parser.add_argument("--name")
parser.add_argument("--etcd", default="http://127.0.0.1:2379")
parser.add_argument("--count", type=int, default=4)
args = parser.parse_args()
name = args.name or f"blackbox-{args.role}"

# The "blackbox" configuration.
etcd = {
    "type": "etcd",
    "hosts": [args.etcd],
}  # the same hosts for both: validation requires it
config = {
    "name": name,
    # Which agents exist and how to reach them.
    "peer_discovery_method": etcd,
    # Who owns a key without a hint: owners announce their keys to etcd.
    "key_lookup_method": etcd,
    # After a restart, announce the keys found on the disk again.
    "replay_existing_keys": True,
    # The reclaimer: above 90% of a disk, evict the least recently used keys down to 80%.
    "eviction_policy": {"type": "LRU", "high_watermark": 0.9, "low_watermark": 0.8},
    # Every client has its own disk.
    "disks": [
        {
            "path": f"/tmp/ssd_pooling-{name}.bin",
            "create": True,
            "capacity_bytes": 64 << 20,
            "unit_bytes": 4096,
        }
    ],
}
agent = Agent(config)

# One buffer for all transfers, registered once before any I/O.
buffer = ctypes.create_string_buffer(SIZE)
address = ctypes.addressof(buffer)
agent.register_memory([(address, SIZE, 0)])


def value(n):
    return (b"%d-" % n * SIZE)[:SIZE]


def key(n):  # no location_hints: the owner is not named
    return {"key": b"key-%d" % n, "namespace": "recipe", "buffer": (address, SIZE, 0)}


def run(handle):
    """Wait for a batch and return its results: [((namespace, key), {status, owner})]."""
    while agent.poll(handle) == "IN_PROG":
        time.sleep(0.001)
    objects = agent.get_results(handle)["objects"]
    agent.release(handle)
    return objects


if args.role != "load":
    for n in range(args.count):
        ctypes.memmove(address, value(n), SIZE)
        _, result = run(agent.batch_store([key(n)]))[0]  # no hint: this agent stores
        assert result["status"] == "SUCCESS", result
        print(f"SET key-{n} -> {result['owner']}")

if args.role != "store":
    for n in range(args.count):
        deadline = time.monotonic() + 30
        while True:  # retry until the writer has announced the key to etcd
            ctypes.memset(address, 0, SIZE)
            _, result = run(agent.batch_load([key(n)]))[
                0
            ]  # no hint: etcd finds the owner
            if result["status"] == "SUCCESS":
                break
            assert time.monotonic() < deadline, result
            time.sleep(0.2)
        assert ctypes.string_at(address, SIZE) == value(n), f"wrong value of key-{n}"
        print(f"GET key-{n} <- {result['owner']}")

if args.role == "store":
    print("serving; close stdin (Ctrl-D) to stop")
    sys.stdin.read()
agent.close()
