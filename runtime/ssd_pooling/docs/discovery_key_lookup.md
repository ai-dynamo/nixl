# Peer discovery and key lookup

A metadata service answers two different questions, configured separately: **peer discovery**
(`peer_discovery_method`: which agents exist and how to reach them) and **key lookup**
(`key_lookup_method`: which owners hold a key when the caller gave no `location_hints`). The
configuration examples, the table of supported combinations and the validation rules are in the
user guide: [Discovery and Key Lookup](../../../fern/docs/pages/user-guide/nixl-ssd-pooling/discovery-key-lookup.md).

A Rust example: `AgentConfig { peer_discovery_method: Some(PeerDiscoveryMethod::Etcd { hosts }),
key_lookup_method: None, ..Default::default() }`. `AgentConfig::validate` (so
`SsdPoolingAgent::new` / `Agent(...)`) enforces the combinations with `invalid_argument`
(`ValueError`).

## How peer membership is learned (independent of key lookup)

The etcd client (`crate::etcd::EtcdClient`) does the membership part on its own:

1. `AgentCore` builds it for an etcd `peer_discovery_method` with the pool as `PeerDirectory`.
2. It publishes `<ns>/ssd_pooling/client-status/<name>` (name, incarnation, heartbeat; the transfer
   metadata is added by `register_memory`), watches that prefix, and calls `add_peer`/`update_peer`/
   `remove_peer` on the pool; stale heartbeats expire.
3. The peer control channel (HELLO/PING) connects to the pool's peers. `get_peers()` and the
   `connected_peers()` of the placement policy are fed by this alone.

The key catalog (`diskuuid/`, `diskid-next`, `diskid-lookup/`, `keyloc/`) is a second function of the
same client, enabled by `EtcdConfig::key_catalog` (default `true`). The agent core sets it to
`false` unless the key lookup is etcd. Then no disk is registered, stored keys are not announced
(`on_key_changes` is a no-op, the client is not even in the key-change fan-out), `replay_existing_keys`
publishes nothing, close does not retire disks, and `find_remote` returns an error if called.

## Reads and placement without a key lookup

Everything below is existing behavior of the data path; the combination only makes it reachable
with etcd membership. Nothing is broadcast or hashed.

- **Load** of an object *with* `location_hints`: the hinted agents are tried in order (this agent's
  own disks first if it is hinted). Works with any discovered peer.
- **Load** of an object *without* hints: only this agent's disks are read. A miss is `NOT_FOUND`
  (not an error), because "no lookup" means "nobody was asked". The task logs a `debug` line containing
  `no key_lookup_method is configured; peers are not asked`.
- **exists** follows the same rule: unhinted objects are checked locally; hinted ones are checked on
  the named peers (`has_lookup` is `false`, so a batch of unhinted objects never contacts a peer).
- **Store** with `location_hints`: the first hint wins (a peer name sends the store to that peer).
  Without hints, `placement_policy` decides: `ALWAYS_LOCAL` stores locally, `RR`/`AUTO` round-robin over
  this agent and the **connected peers**, which etcd membership supplies. The owner of the store
  decides the disk. Nothing is published to etcd, so other agents can read the key only when their
  callers pass the owner's name as a hint (the application keeps the key→owner mapping, for
  example in the key-change callback of the owner or from the store result `owner`).
- Mixed clusters are fine: a combined agent and a discovery-only agent see each other as peers; the
  combined agent's keys are found by combined agents only, the discovery-only agent's keys are not
  in the catalog. With `RR`/`AUTO` placement a combined agent may send an unhinted store to a
  discovery-only owner; that owner announces nothing, so the key cannot be found by lookup, not
  even by the agent that stored it (it needs the owner from the store result as a hint). Use one
  kind of agent per cluster when keys are placed without hints.

## Adding a method

A new key lookup (for example a deterministic hash of the key onto the peer set) is a new
`KeyLookupMethod` variant that resolves to an `Rc<dyn RemoteKeyLookup>` in `agent/core.rs`
(`find_remote(ids) -> LocationHints`, `provider()` for traces). It combines with etcd discovery as
the `Callback` variant already does. The implementation supports no hashing, value updates or broadcast.
