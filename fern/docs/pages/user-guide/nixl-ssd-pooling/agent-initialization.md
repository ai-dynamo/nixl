---
title: Agent Initialization
description: Create an NSP Agent from one configuration, register memory, connect peers and shut it down.
---

An Agent is created from a single configuration. In Python this is a dictionary passed to `Agent`. In Rust it is an `AgentConfig` passed to `SsdPoolingAgent::new`. This page describes how the settings fit together and what to do after the Agent exists.

```python
from nixl.ssd_pooling import Agent

agent = Agent({
    "name": "node0",
    "disks": [{"path": "/mnt/nvme0/pool.bin", "create": True, "capacity_bytes": 1 << 40}],
    "peer_discovery_method": {"type": "etcd", "hosts": ["http://etcd:2379"]},
    "key_lookup_method": {"type": "etcd", "hosts": ["http://etcd:2379"]},
    "eviction_policy": {"type": "LRU"},
    "replay_existing_keys": True,
})
```

The constructor checks the whole configuration. A wrong value raises `ValueError` or `TypeError`, and a failure to start the UCX backend, the staging memory or a disk raises `RuntimeError`.

## Configuring an Agent

**Identity and disks.** Every Agent needs a unique `name`. Other Agents and your location hints use it to refer to this Agent. The `disks` list names the SSD files or devices this Agent owns. Each disk has a path, may be created with a given capacity, and may be pinned to a NUMA node. An Agent without disks can still serve as a client of other Agents' disks. See [Stores and Loads](/nixl/user-guide/nixl-ssd-pooling/store) for the disk settings.

**Metadata.** `peer_discovery_method` tells the Agent how to find its peers, and `key_lookup_method` tells it how to find the owner of a key. Both use etcd, a TCPStore, or nothing, and a lookup can also be your own callback. Not every pair works, see [Discovery and Key Lookup](/nixl/user-guide/nixl-ssd-pooling/discovery-key-lookup) and [Metadata Providers](/nixl/user-guide/nixl-ssd-pooling/metadata-providers).

**Placement and eviction.** `placement_policy` decides where stores without a location hint go. The default keeps them on this Agent's disks. `eviction_policy` makes room on full disks. It is off by default, so a full disk fails stores unless you set `LRU` or delete keys yourself. See [Stores and Loads](/nixl/user-guide/nixl-ssd-pooling/store) and [Delete and Eviction](/nixl/user-guide/nixl-ssd-pooling/delete).

**Key notifications and restarts.** A `key_change_callback` reports the keys this Agent stores and removes. With `replay_existing_keys`, the Agent reports and announces the keys it recovered from its disks after a restart. With `clean_start`, it ignores them and starts empty. See [Key Location](/nixl/user-guide/nixl-ssd-pooling/key-location).

**Memory and timeouts.** The Agent copies data through a pool of staging slots, 8 slots of 32 MiB by default. The slot size is also the largest object it moves to or from another Agent. Local disk I/O is not limited by it. `load_timeout_ms` (30 seconds) and `store_timeout_ms` (5 minutes) bound requests to other Agents. `direct_receive` lets owners write loaded data straight into your buffers. It is on by default.

**Logging.** The Agent is silent by default. `log_level` and `log_target` turn on its log records and route them to Python logging or to stderr.

## Startup sequence

1. **Create the Agent.** If it finds data on its disks, it recovers the keys of the last checkpoint.
2. **Register your memory once.** Call `register_memory` with all buffers you will use for stores and loads, before the first store or load. The list may be empty for an Agent that only serves peers. This call also makes the Agent reachable: until it runs, the Agent does not greet or answer peers, and operations that involve other Agents fail with `RuntimeError`. Keep the memory alive until you close the Agent.
3. **Wait for the replay.** With `replay_existing_keys`, stores, loads and existence checks raise `RuntimeError`, and peer requests wait, until the key-change callback has processed all recovered keys. Retry until the call is accepted.
4. **Connect the peers.** With etcd or TCPStore discovery, the Agents find each other. Without discovery, send the transfer information of each Agent (`info()["transfer"]`) to the other nodes and call `add_peer` on both sides.
5. **Use the Agent.** Store, load, check and delete keys. See [Stores and Loads](/nixl/user-guide/nixl-ssd-pooling/store).

## Shutdown

Release all handles, then call `close()`. A clean close saves the disk state so that the next start recovers the keys. A close can wait for a transfer to a peer that died until UCX reports it as failed, which takes about 15 seconds by default. Do not call `close()` from the key-change callback.
