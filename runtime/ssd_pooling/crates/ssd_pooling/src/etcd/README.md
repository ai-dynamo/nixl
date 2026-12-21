# etcd

Peer discovery and a cluster-wide key/disk catalog on top of an etcd cluster, spoken to over
the etcd v3 JSON/HTTP gateway (`http://host:port`, no TLS, no authentication).

One `EtcdClient` per agent does three things (the last two only with
`EtcdConfig::key_catalog`, the default; the agent turns it off for etcd discovery without an etcd
key lookup, see `docs/discovery_key_lookup.md`):

- **Membership**: publishes this agent's member record (name, incarnation, transfer
  metadata), refreshes it periodically, watches the other members and feeds them into the
  agent's `PeerDirectory` (`add_peer` / `update_peer` / removal), and expires peers whose
  heartbeat is too old.
- **Disk catalog**: gives every local disk a cluster-wide numeric id (allocated by
  compare-and-swap, stable per disk UUID) and records which disks hold a key.
- **Key lookup**: `find_remote` resolves keys to the owners (agent name + device) holding them.
  The client also implements `KeyChangeObserver`, so stored/removed keys are announced to the
  catalog through the agent's key-change fan-out.

All keys live under `<namespace>/ssd_pooling/` (`client-status/<name>`, `diskuuid/<uuid>`,
`diskid-next`, `diskid-lookup/<id>`, `keyloc/<namespace>/<key>`).

## Typical use

```rust
use ssd_pooling::etcd::{EtcdClient, EtcdConfig, EtcdDisk};

let mut cfg = EtcdConfig::new(vec!["http://127.0.0.1:2379".to_owned()]);
cfg.namespace = Some("/my/cluster".to_owned()); // default: $NIXL_ETCD_NAMESPACE or /nixl/agents

// `info` is the agent's LocalAgentInfo { name, incarnation, .. }; `peers` an Rc<dyn PeerDirectory>.
let client: Rc<EtcdClient> = EtcdClient::new(cfg, &info, peers)?; // no I/O yet

client.set_disks(vec![EtcdDisk {
    device_id: 1,
    uuid: "disk-uuid".into(),
    generation: "g1".into(),
    numa_node: Some(0),
}]);                       // before start()
client.start();            // spawns the publish / discovery / expiry tasks

// After memory registration, make this agent importable by its peers:
client.publish_transfer(transfer_metadata);

// Wait for the member record to be visible:
while !client.registered() { /* yield */ }
```

Looking up where keys live:

```rust
let hints: LocationHints = client.find_remote(vec![(namespace, key_bytes)]).await?;
```

Keys that no agent announced are absent from the result. Disks whose owner is retired, offline,
stale or unknown are skipped: a key keeps its live owners and is absent if it has none. Corrupt
catalog data (invalid disk record, missing `diskid-lookup` record) still fails the lookup.

Shutdown:

```rust
client.close().await?; // stops the tasks, publishes an "offline" record
```

## Rules a caller must know

- **Threading**: the client is `!Send` (`Rc`, `RefCell`). Create and use it on the agent
  thread; `start()` uses `tokio::task::spawn_local` and requires a running `LocalSet`.
- **Lifecycle**: `new` -> `set_disks` -> `start` -> `publish_transfer` -> `close`.
  `set_disks` must precede `start`. `close` is idempotent; after it the client is unusable.
- **Fencing**: a member record carries the agent's `incarnation`. If another incarnation of the
  same agent name takes over the record, the older client reports `fenced() == true` and stops
  publishing; its `registered()` turns false.
- **Errors**: `new` fails on an invalid host URL (only `http://host[:port]`, no path, query,
  IPv6 or userinfo), an empty host list, an empty namespace, or an agent name containing `/`.
  Network failures during publication and discovery are retried every `EtcdConfig::retry`;
  with several hosts the client fails over to another replica.
  A `PeerDirectory` rejection of one peer (`add_peer` / `update_peer` error) is logged
  (rate limited) and does not abort discovery; the peer stays undiscovered (or keeps its previous
  entry) and the next change of its record retries.
- **Timings**: `EtcdConfig` defaults are heartbeat 300 s, retry 1 s, expiry sweep 15 s, peer
  TTL 600 s; tests shorten them by assigning the public fields.

## Stale reads

Key and disk lookups (`find_remote`) and the membership snapshot use etcd serializable reads:
any replica answers, the result may lag. Reads that feed a compare-and-swap (own record, catalog
registration and announce/drop) stay linearizable, so a stale value cannot decide a write.
`find_remote_fresh` (used by [delete](../../../../docs/delete.md), which must reach every owner) reads
linearizably.
`tests/etcd_serializable.rs` checks the request bodies.

## Other public items

- `HttpClient` — the minimal etcd gateway client (`request`, `current_endpoint`); used directly
  only to inspect or seed etcd state in tests.
- `codec::{encode_base64, decode_base64}` — base64 helpers matching the gateway's encoding of
  keys and values.
- Items marked `#[doc(hidden)]` (`catalog_registered`, `disk_id`, `set_batch_attempts_for_test`) exist for tests.
