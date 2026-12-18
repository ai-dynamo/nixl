---
title: Metadata Providers
description: Use etcd or a PyTorch TCPStore for peer discovery and key locations.
---

A metadata provider tells Agents who the other Agents are and which Agent holds which key.
Two are built in: etcd and TCPStore. Object bytes never pass through a provider. They move
between Agents over NIXL and UCX. For the valid combinations of `peer_discovery_method` and
`key_lookup_method`, see
[discovery and key lookup](/nixl/user-guide/nixl-ssd-pooling/discovery-key-lookup). For how loads use
the provider, see [key location](/nixl/user-guide/nixl-ssd-pooling/key-location).

| | etcd | TCPStore |
|---|---|---|
| Use for | Long-lived deployments | One job with a bounded number of Agents |
| Service | Replicated etcd cluster | One TCPStore server per job |
| Durable | Yes | No, memory of the server only |
| Server failure | Agents fail over to another configured host | No failover |
| Agents need | A reachable etcd | A reachable TCPStore; no PyTorch |

## etcd

Use etcd when metadata must survive restarts of the service or when several jobs share one
deployment.

```python
from nixl.ssd_pooling import Agent

etcd = {"type": "etcd", "hosts": ["http://127.0.0.1:2379"]}
agent = Agent({"name": "worker-a",
               "peer_discovery_method": etcd,
               "key_lookup_method": etcd})
agent.register_memory([])
```

- List several `hosts` for a replicated cluster. The client picks one and switches to
  another if it fails.
- All Agents of one deployment use the same prefix. The environment variable
  `NIXL_ETCD_NAMESPACE` sets it and defaults to `/nixl/agents`. Use a different value to
  isolate deployments on one etcd.
- Members: every Agent registers its name, status, heartbeat and the transfer metadata that
  peers need. Agents watch the prefix and learn about joins, updates and leaves.
- Key locations: with `key_lookup_method` etcd, Agents record which disks hold each key and
  look it up when a load has no hint. An Agent keeps its disk identity across restarts, so
  recovered keys stay valid.
- Registration is refreshed at least every 300 s. A closed Agent marks itself offline. A
  killed Agent expires, and its stale key entries are ignored because lookups check that the
  owner is alive.

What the client sees:

- A key whose owners are offline, expired or unknown is `NOT_FOUND`. A recorded location is
  a hint, not a guarantee.
- An unreachable or unhealthy etcd, or corrupt records, give `ERROR`.
- A store whose announcement fails is `ERROR`, and a value that call wrote is taken off the
  disk again.
- Start a second incarnation of an Agent on the same disks only after the first is dead.
  Otherwise stale entries can cause false hits or misses.
- Requirement: etcd must be reachable from every Agent.

## TCPStore

Use TCPStore when you want a job-scoped provider without running an etcd service. Only the
server process needs PyTorch. Agents use a native client and do not import `torch`.

Start the server in an environment with PyTorch and keep it running for the job:

```python
from datetime import timedelta
from threading import Event
from torch.distributed import TCPStore

store = TCPStore("10.0.0.5", 29501, world_size=None, is_master=True,
                 timeout=timedelta(seconds=10), wait_for_workers=False,
                 use_libuv=True)
print(store.port, flush=True)
Event().wait()
```

Configure every Agent with the same server and namespace:

```python
from nixl.ssd_pooling import Agent

store = {"type": "tcpstore", "host": "10.0.0.5", "port": 29501,
         "namespace": "job-unique-run-id"}
agent = Agent({"name": "worker-b",
               "peer_discovery_method": store,
               "key_lookup_method": store})
agent.register_memory([])
```

- `host` is a numeric IP address (IPv4 or IPv6), not `localhost`. `port` is the actual,
  nonzero port, so read it from the server if you started it with port 0.
- `namespace` is required and separates one job run from another. Use a unique ID per run.
  Every Agent of the job shares it. Every active Agent needs a distinct `name`. Starting an
  Agent under a name already in use replaces the old one.
- Agents need no process group, CUDA or training framework. Unknown fields in the
  dictionary, such as credentials, are rejected.
- Members: Agents register their name, heartbeat and transfer metadata. They poll about
  once per second and treat a peer as expired after 5 s without heartbeat. Hosts need
  synchronized clocks, or peers can expire by mistake.
- Key locations: Agents record which disks hold each key, and an Agent keeps its disk
  identity across restarts, so recovered keys stay valid.
- Peer traffic does not use the TCPStore port. A peer address is NIXL transfer metadata, so
  `register_memory` (an empty list for a pure owner) is what makes an Agent usable by peers.

What the client sees:

- A key whose owners are offline, expired or unknown is `NOT_FOUND`.
- An unreachable or unresponsive server, or corrupt records, give `ERROR` after a timeout of
  a few seconds. Agents retry registration every second, so a server that is down at start
  only delays it. Stores and lookups wait up to 10 s for registration, then raise an error.
- A store whose announcement fails is `ERROR` even if the local write worked. Storing again
  repeats the announcement.
- There is no failover and no persistence. If the server restarts or loses data, stop the
  Agents, use a new namespace and republish with `replay_existing_keys=True`.
- If another process takes over an Agent's name, the older Agent stops publishing and every
  later operation on its provider fails. Create the Agent again.
- The server keeps old entries until it exits, so run one server per job and watch its
  memory.
- Connections have no authentication or TLS. Keys, addresses and transfer metadata are
  readable and writable by anyone who reaches the server. Use a trusted job network and never
  expose the port.
- Requirement: PyTorch with `TCPStore` on the server host, and a server reachable from every
  Agent. The Agents talk to the PyTorch server with a native client built against its
  current protocol, so test the server version before you upgrade PyTorch.
