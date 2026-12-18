---
title: Discovery and Key Lookup
description: Configure peer discovery and key lookup independently.
---

A metadata service answers two different questions. They are configured separately:

| Responsibility | Question | Config field (Rust / Python) | Methods |
|---|---|---|---|
| **Peer discovery** | Which agents exist and how do I reach them (member record, transfer metadata)? | `peer_discovery_method` | `Etcd { hosts }`, `TcpStore { host, port, namespace }`; `None`: the application calls `add_peer` / `update_peer` |
| **Key lookup** | Which owners hold this key, when the caller gave no `location_hints`? | `key_lookup_method` | `Etcd { hosts }`, `TcpStore {..}`, `Callback(lookup)`; `None`: no lookup |

```python
# One service for both (the usual configuration):
Agent({"name": "a",
       "peer_discovery_method": {"type": "etcd", "hosts": [url]},
       "key_lookup_method": {"type": "etcd", "hosts": [url]}})

# etcd membership, no key locations published or looked up:
Agent({"name": "a", "peer_discovery_method": {"type": "etcd", "hosts": [url]}})

# etcd membership, caller-supplied owner lookup:
Agent({"name": "a", "peer_discovery_method": {"type": "etcd", "hosts": [url]},
       "key_lookup_method": my_lookup})
```

## Supported combinations

Rows are the `peer_discovery_method`, columns the `key_lookup_method`. Not every pair is supported.

|  | Key Lookup:<br/>none | Key Lookup:<br/>callback | Key Lookup:<br/>etcd | Key Lookup:<br/>TCPStore |
|---|---|---|---|---|
| **Peer Discovery:<br/>none** (`add_peer`) | ✅ Peers come from `add_peer`. Unhinted loads read the local disks only. Remote reads need `location_hints`. | ✅ Peers come from `add_peer`. Your callback finds the owners of unhinted keys. | ❌ The key catalog needs its own service for discovery. | ❌ The lookup needs TCPStore discovery. |
| **Peer Discovery:<br/>etcd** | ✅ etcd membership only. Keys are not published or looked up. Remote reads need `location_hints`. | ✅ etcd membership. Your callback finds the owners of unhinted keys. | ✅ Membership plus the key catalog, with the same hosts for both. Other hosts: ❌ | ❌ The lookup needs TCPStore discovery. |
| **Peer Discovery:<br/>TCPStore** | ❌ TCPStore discovery requires the TCPStore key lookup. | ❌ TCPStore discovery requires the TCPStore key lookup. | ❌ The lookup needs etcd discovery. | ✅ Membership plus the key catalog, with the same server and namespace for both. |

To keep etcd membership without publishing key locations, set only `peer_discovery_method`.

`replay_existing_keys` additionally needs a `key_change_callback` or an etcd/tcpstore
`key_lookup_method` (a callback lookup or no lookup announces no keys).

## Validation

Creating an agent fails with an invalid-argument error (`ValueError` in Python) in these cases:

- An etcd `key_lookup_method` without an etcd `peer_discovery_method` on the **same hosts**. The two
  lists must be identical, in the same order and spelling. The lookup resolves an owner through the
  member records of the same etcd. A disk whose owner is offline, stale or unknown is skipped.
- A TCPStore `key_lookup_method` without TCPStore discovery on the same server and namespace.
- A TCPStore `peer_discovery_method` without a TCPStore `key_lookup_method`. TCPStore discovery
  without key lookup is not supported (etcd only).
- `replay_existing_keys` without a `key_change_callback` and without an etcd or TCPStore key lookup.
  A callback lookup or no lookup announces no keys.

A callable as `peer_discovery_method` is a `TypeError` in Python. A callback cannot discover peers.

## How peer membership is learned

With an etcd `peer_discovery_method`, each agent publishes a member record (name, incarnation,
heartbeat, and the transfer metadata after `register_memory`) and watches the records of the others.
It adds, updates and removes peers as records appear, change and expire. Stale heartbeats expire.
Agents then connect to each other. `get_peers()` and the peers used by `placement_policy` come from
this alone.

Key locations are a separate function, active only when `key_lookup_method` is etcd. Without it, no
disk is registered, stored keys are not announced, and `replay_existing_keys` publishes nothing.

## Reads and placement without a key lookup

Nothing is broadcast or hashed.

- **Load** with `location_hints`: the hinted agents are tried in order (this agent's own disks first
  if it is hinted). Works with any discovered peer.
- **Load** without hints: only this agent's disks are read. A miss is `NOT_FOUND`, not an error,
  because no lookup means nobody was asked. The agent logs a `debug` line containing
  `no key_lookup_method is configured; peers are not asked`.
- **`batch_exists`** follows the same rule: unhinted objects are checked locally, hinted ones on the
  named peers. A batch of unhinted objects never contacts a peer.
- **Store** with `location_hints`: the first hint wins (a peer name sends the store to that peer).
  Without hints, `placement_policy` decides: `ALWAYS_LOCAL` stores locally, `RR` and `AUTO`
  round-robin over this agent and the connected peers. The owner of the store picks the disk.
  Nothing is published, so other agents can read the key only when their callers pass the owner's
  name as a hint. The application keeps the key-to-owner mapping, for example from the store result
  `owner` or the key-change callback of the owner.
- Mixed clusters work: a combined agent and a discovery-only agent see each other as peers. Only
  combined agents find the keys of combined agents. With `RR` or `AUTO` placement, a combined agent
  may send an unhinted store to a discovery-only owner. That owner announces nothing, so lookup
  cannot find the key, not even from the agent that stored it. That agent needs the owner from the
  store result as a hint. Use one kind of agent per cluster when keys are placed without hints.
