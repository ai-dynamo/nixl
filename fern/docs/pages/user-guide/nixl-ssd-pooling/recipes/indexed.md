---
title: Indexed
description: etcd discovery only, with a client index and hints.
---

The client owns the placement. SSD Pooling only moves bytes. The client keeps its own index of
`key -> owner`, chooses the owner of each store, and deletes keys itself when a disk gets full.

No `add_peer` call is needed: the peers are managed through etcd. The key locations are not
handled by SSD Pooling at all: nothing about keys goes to etcd, and the client's own index holds
them.

## Who does what

| Job | Done by | How |
|---|---|---|
| **Peer discovery** (which agents exist, how to reach them) | etcd and SSD Pooling | Every agent publishes a member record to etcd and watches the others. SSD Pooling connects to the peers it finds. The client reads them with `get_peers()`. |
| **Key lookup** (which agent holds a key) | nobody | There is no key lookup. Nothing is published to etcd about keys and nothing is looked up. |
| **Hints and peers** | the client | The client picks the owner of every store from `get_peers()` and `disk_capacity()`, passes it as the `location_hints` entry of every store, load and delete, and records the owner of each key in its own index. |
| **Reclamation** (making room on a full disk) | the client | SSD Pooling never evicts. The client reads `disk_capacity()` and removes keys with `batch_delete`. |

## The loop of the client

1. **Learn the peers.** `get_peers()` lists the peers and their state. Use the `connected` ones.
2. **Read the space.** `disk_capacity()` returns, per agent (this one and every peer), the disks
   with `capacity_bytes`, `used_bytes`, `reserved_bytes` and `free_bytes`.
   - Check the disk `status` first. `failed` means unusable (all numbers are 0), not full.
   - An agent that is not `reachable` has unknown space, not free space. Do not place on it.
   - The numbers are advisory: stores and deletes change them at any time, and the
     allocator is first-fit, so `free_bytes` does not guarantee that a value fits.
3. **Choose the owner.** The example takes the agent with the lowest used fraction.
4. **Delete when too full.** If one more value would take that agent above 75% of its
   capacity, the client deletes its oldest keys on that agent with `batch_delete` (hint: the
   owner) and removes them from its index. `NOT_FOUND` for a delete means the key is already
   gone. A deleted key may be stored again only with the same value.
5. **Store with the owner as the hint.** Record the `owner` of the result in the index.
6. **Load and delete with the index.** Pass the recorded owner as the hint. Without a hint
   (and with no lookup) only this agent's own disks are read, so a missing hint is a miss.

The delete policy (oldest first, one threshold) belongs to the client. Replace it with
whatever the application knows about its keys.

## Run it

`examples/recipes/indexed.py`, two processes against one etcd. The names must differ.

```text
python examples/recipes/indexed.py --name b --count 0   # terminal 1: a storage node, writes nothing
python examples/recipes/indexed.py --name a --peers 1   # terminal 2: the client
```

Each node has a 1 MiB disk that holds about 16 values of 64 KiB. The client writes 40 values,
spreads them over `a` and `b`, and prints `SET` and `DEL` lines. The writes fill both disks
past 0.75, so about half of the keys are deleted. At the end it loads every key that is left,
with the owner from its index as the only hint, and prints `GET key-N <- owner`. Other flags:
`--count N` and `--etcd URL`. The index lives in the process: a real client keeps it where it
keeps its other state.

## What it sets

```python
Agent({
    "name": "indexed",
    "peer_discovery_method": {"type": "etcd", "hosts": [url]},
    "eviction_policy": {"type": "NONE"},
    "disks": [...],
})
```

| Setting | Value | Why |
|---|---|---|
| `peer_discovery_method` | etcd | Agents find each other (`get_peers`, `disk_capacity`). |
| `key_lookup_method` | not set | Nothing is published to etcd and nothing is looked up. The client already knows the owner. |
| `eviction_policy` | `NONE` (the default) | No reclaimer. A key leaves only through `batch_delete`. |
| `location_hints` | `[owner]` on every store, load and delete | The owner comes from the client's index. |

Everything else keeps its default. `replay_existing_keys` stays off: nothing would announce the
keys. See [Peer discovery and key lookup](/nixl/user-guide/nixl-ssd-pooling/discovery-key-lookup) for this combination.

## What you get

- No etcd traffic for keys, so no etcd load that grows with the number of keys.
- Full control of where a key lives and of what is deleted.
