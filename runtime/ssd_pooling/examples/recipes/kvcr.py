# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recipe "kvcr" (see fern/docs/pages/user-guide/nixl-ssd-pooling/recipes/kvcr.md).

This is how KVCR (https://github.com/ai-dynamo/kvcr) uses SsdPooling as its SSD tier (G3): an embedded Agent per KVCR instance.

- No etcd and no TCPStore. KVCR exchanges the transfer metadata of the Agents itself (here:
  one JSON file per agent in a shared directory) and calls add_peer.
- KVCR keeps the key index: key changes arrive through key_change_callback (and, after a
  restart, replay_existing_keys); a load names the owners in location_hints.
- Placement is always local, there is no reclaimer.
- The DRAM pool (KVCR's G2) is registered once, before any I/O, in one register_memory call.

Two processes (the names must differ; they share --dir):

    python kvcr.py --role store --name owner   # terminal 1: spills blocks to its SSD, then serves
    python kvcr.py --role load  --name reader  # terminal 2: reads them from the owner's SSD

Run `--role store --count 0` again with the same name to see the replay of the stored keys.
Other flags: --dir DIR (default /tmp/ssd_pooling-kvcr-recipe) and --count N (default 4).
"""

import argparse
import ctypes
import json
import os
import queue
import sys
import threading
import time
from typing import Any

from nixl.ssd_pooling import Agent

BLOCK = 64 << 10  # KVCR block size: every value is one whole block
NAMESPACE = "recipe.layout-1.hex-v1"  # model/layout of the cache; KVCR requires the .hex-v1 suffix

parser = argparse.ArgumentParser()
parser.add_argument("--role", choices=["store", "load"], required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--dir", default="/tmp/ssd_pooling-kvcr-recipe")
parser.add_argument("--count", type=int, default=4)
args = parser.parse_args()
os.makedirs(args.dir, exist_ok=True)
disk = f"{args.dir}/{args.name}.bin"


def raw_key(n):
    """A binary KVCR block key (1-128 bytes)."""
    return bytes([n]) * 16


# KVCR hands SsdPooling its keys hex-encoded (lowercase), so any binary key is a valid SsdPooling key.
def ssd_pooling_key(n):
    return raw_key(n).hex().encode()


def value(n):
    return (b"%d-" % n * BLOCK)[:BLOCK]


def say(text):
    """One write per line: log lines of NIXL/UCX on the same pipe cannot split it."""
    os.write(1, (text + "\n").encode())


events: queue.Queue[Any] = (
    queue.Queue()
)  # key changes, filled on a SsdPooling thread: hand them over, do not block


def on_key_change(batch: list[Any]) -> None:
    for event in batch:
        events.put(event)


# The "kvcr" configuration.
agent = Agent(
    {
        "name": args.name,
        # No peer_discovery_method and no key_lookup_method: KVCR learns of its peers elsewhere and
        # names the owner of every key in location_hints.
        # Every key change is reported here. replay_existing_keys makes a restarted Agent report the
        # keys it finds on its disk again, so KVCR rebuilds its index from the SSD.
        "key_change_callback": on_key_change,
        "replay_existing_keys": True,
        "placement_policy": {
            "type": "ALWAYS_LOCAL"
        },  # stores land on this Agent's own disk
        "staging_slot_bytes": BLOCK,
        "disks": [
            {
                "path": disk,
                # KVCR never creates media itself; here the first run creates the file.
                "create": not os.path.exists(disk),
                "capacity_bytes": 8 << 20,
                "unit_bytes": 4096,
                "key_bytes": 256,  # full binary keys (hex-encoded) of up to 128 bytes
            }
        ],
    }
)

# The DRAM pool of KVCR (G2): the blocks live here. Registered once per Agent lifetime, in one
# list that holds every host extent; it is never registered again.
pool = ctypes.create_string_buffer(args.count * BLOCK or BLOCK)
address = ctypes.addressof(pool)
agent.register_memory([(address, len(pool), 0)])


def run(handle):
    """Wait for a batch and return its results: [((namespace, key), {status, owner})]."""
    while agent.poll(handle) == "IN_PROG":
        time.sleep(0.001)
    objects = agent.get_results(handle)["objects"]
    agent.release(handle)
    return objects


# The empty batch_exists is KVCR's replay marker: it raises RuntimeError while the replay runs.
# Once it is accepted, the callback has processed every replayed event.
while True:
    try:
        marker = agent.batch_exists([])
        break
    except RuntimeError:
        time.sleep(0.01)
run(marker)
replayed = []
while not events.empty():
    replayed.append(events.get())
say(f"REPLAYED {len(replayed)}")
for event in sorted(replayed, key=lambda e: e["sequence"]):
    say(
        f"  {event['kind']} {bytes.fromhex(event['key'].decode()).hex()} on {event['owner']}"
    )

# Peers: SsdPooling has no discovery here. Publish our transfer metadata (exported after the
# registration) and add_peer every other agent that publishes theirs. Both sides must do it.
transfer = agent.info()["transfer"]
endpoint = {"backend": transfer["backend"], "metadata_hex": transfer["metadata"].hex()}
with open(f"{args.dir}/{args.name}.tmp", "w") as f:
    json.dump(endpoint, f)
os.replace(f"{args.dir}/{args.name}.tmp", f"{args.dir}/{args.name}.json")
peers = []


done = threading.Event()


def watch():
    while not done.is_set():
        for entry in sorted(os.listdir(args.dir)):
            owner = entry[: -len(".json")]
            if entry.endswith(".json") and owner != args.name and owner not in peers:
                text = json.load(open(f"{args.dir}/{entry}"))
                agent.add_peer(
                    owner,
                    {
                        "transfer": {
                            "backend": text["backend"],
                            "metadata": bytes.fromhex(text["metadata_hex"]),
                        }
                    },
                )
                peers.append(owner)
        time.sleep(0.05)


watcher = threading.Thread(target=watch, daemon=True)
watcher.start()

if args.role == "store":
    # Spill: store blocks from the pool to the local SSD.
    for n in range(args.count):
        ctypes.memmove(address + n * BLOCK, value(n), BLOCK)
    objects = [
        {
            "key": ssd_pooling_key(n),
            "namespace": NAMESPACE,
            "buffer": (address + n * BLOCK, BLOCK, 0),
        }
        for n in range(args.count)
    ]
    for (_, key), result in run(agent.batch_store(objects)) if objects else []:
        assert result["status"] == "SUCCESS", result
        say(f"SET {bytes.fromhex(key.decode()).hex()} -> {result['owner']}")
    # The callback, not the store result, tells KVCR that the key is readable (STORED).
    stored = 0
    deadline = time.monotonic() + 30
    while stored < args.count and time.monotonic() < deadline:
        event = events.get(timeout=1)
        stored += event["kind"] == "STORED"
    assert stored == args.count, "missing STORED callbacks"
    say(f"STORED {stored}")
    say("serving; close stdin (Ctrl-D) to stop")
    sys.stdin.read()
else:
    # Read the blocks of the owner: its name comes from the request hint of KVCR (here: the
    # file it published). Local first, then the owner: both locations stay eligible.
    while not peers:
        time.sleep(0.05)
    owner = peers[0]
    while agent.get_peers().get(owner, {}).get("state") != "connected":
        time.sleep(0.05)
    for n in range(args.count):
        ctypes.memset(address + n * BLOCK, 0, BLOCK)
        request = [
            {
                "key": ssd_pooling_key(n),
                "namespace": NAMESPACE,
                "buffer": (address + n * BLOCK, BLOCK, 0),
                "location_hints": [args.name, owner],
            }
        ]
        # The owner answers only once it has added us: retry until it has.
        deadline = time.monotonic() + 30
        while True:
            _, result = run(agent.batch_load(request))[0]
            if result["status"] == "SUCCESS" or time.monotonic() > deadline:
                break
            time.sleep(0.1)
        assert result["status"] == "SUCCESS", result
        assert ctypes.string_at(address + n * BLOCK, BLOCK) == value(
            n
        ), f"wrong value of key {n}"
        say(f"GET {raw_key(n).hex()} <- {result['owner']}")
done.set()  # no add_peer after close
watcher.join()
agent.close()
