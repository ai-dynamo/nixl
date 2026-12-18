---
title: Blackbox
description: etcd discovery and key lookup with the reclaimer on.
---

This recipe is the configuration SGLang HiCache uses. The application treats SSD Pooling as a blackbox: it stores
and loads objects by key and never says which agent owns a key.

No `add_peer` call is needed: the peers are managed through etcd. The key locations are handled
internally, also through etcd. The application only calls `batch_store` and `batch_load`.

## Who does what

| Job | Done by | How |
|---|---|---|
| **Peer discovery** (which agents exist, how to reach them) | etcd and SSD Pooling | Every agent publishes a member record to etcd and watches the others. SSD Pooling connects to the peers it finds (`get_peers()`). The application calls nothing. |
| **Key lookup** (which agent holds a key) | etcd and SSD Pooling | An owner announces every key it stores to etcd. A load without hints asks etcd for the owners. |
| **Hints and peers** | SSD Pooling | The application passes no `location_hints`. A store goes to the disks of the calling agent. Reads find the owner through the key lookup. |
| **Reclamation** (making room on a full disk) | SSD Pooling | The LRU reclaimer evicts the least recently used keys. The application never deletes to free space. |

The application keeps no index and makes no placement decisions.

## Run it

`examples/recipes/blackbox.py` sets and gets four keys (`key-0` to `key-3`, 64 KiB each, no
`location_hints`) and checks the values.

One process (stores, then loads):

```text
python examples/recipes/blackbox.py --etcd http://127.0.0.1:2379
```

Two processes (the writer owns the keys and serves them; both agents have a disk, and the
reader finds the owner through etcd; the names must differ):

```text
python examples/recipes/blackbox.py --role store --name writer   # terminal 1, Ctrl-D stops
python examples/recipes/blackbox.py --role load  --name reader   # terminal 2
```

The reader prints `GET key-0 <- writer` and so on. It retries a key until the writer has
announced it. Other flags: `--count N` (keys, default 4) and `--etcd URL`.

## What it sets

```python
Agent({
    "name": "blackbox",
    "peer_discovery_method": {"type": "etcd", "hosts": [url]},
    "key_lookup_method": {"type": "etcd", "hosts": [url]},
    "replay_existing_keys": True,
    "eviction_policy": {"type": "LRU", "high_watermark": 0.9, "low_watermark": 0.8},
    "disks": [...],
})
```

| Setting | Value | Why |
|---|---|---|
| `peer_discovery_method` | etcd | Agents find each other through the etcd member records. No `add_peer` calls. |
| `key_lookup_method` | etcd (same hosts) | Owners announce stored keys to etcd. A load without `location_hints` asks etcd who owns the key. |
| `eviction_policy` | `LRU`, high 0.9, low 0.8 | The reclaimer is on. Above 90% of a disk it evicts the least recently used keys down to 80%. A store that does not fit evicts what it needs. |
| `replay_existing_keys` | `True` | After a restart the agent announces the keys found on its disks again, so other agents can find them. |
| `placement_policy` | default `ALWAYS_LOCAL` | A store goes to the disks of the calling agent. Reads of keys on other agents work through the lookup. |

Everything else keeps its default.

## What you get

- `batch_store` and `batch_load` with empty `location_hints`; the lookup does the rest.
- A cluster that grows by starting another agent with the same etcd and a new name.
- Disks that make room by themselves instead of failing stores.
