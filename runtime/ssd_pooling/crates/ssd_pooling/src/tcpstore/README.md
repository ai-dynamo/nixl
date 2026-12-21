# tcpstore

Job-scoped discovery and key-location provider on top of a PyTorch `TCPStore`
server. It speaks the TCPStore wire protocol directly (only `VALIDATE` and
`COMPARE_SET`), so no PyTorch is needed in the process. Agents of one job
share a store and a namespace; through it they

- register as members (heartbeat, expiry, fencing of stale incarnations),
- publish their disk catalog (disk UUID, generation, NUMA node),
- publish which disks hold which object keys,
- resolve the owners of keys held by other agents.

Public surface: `TcpStoreClient` and `TcpStoreDisk`. (`Transport`,
`CasRequest` and `TransportError` are the low-level wire client; they are
`#[doc(hidden)]` test support.)

## Typical use

The agent selects this service through `PeerDiscoveryMethod::TcpStore` and
`KeyLookupMethod::TcpStore { host, port, namespace }` (same server and namespace). Wiring a client by hand looks like this:

```rust
let client = TcpStoreClient::new(
    "10.0.0.5",          // numeric IP, not a host name
    29500,               // TCPStore port, non-zero
    "job-1234",          // namespace: 1..=1024 bytes
    &local_agent_info,   // &LocalAgentInfo: name, endpoint, ...
    peer_directory,      // Rc<dyn PeerDirectory>: where discovered peers are recorded
)?;                      // Rc<TcpStoreClient>, no I/O yet

client.set_disks(vec![TcpStoreDisk {
    device_id,
    uuid: "disk-uuid".into(),
    generation: "g1".into(),
    numa_node: Some(0),
}]);                      // once, before start()
client.start();           // spawns registration + heartbeat + discovery
client.publish_transfer(transfer_metadata); // once memory is registered
```

Key announcements and lookups go through the event traits:

```rust
// Publish: add/remove this agent's disk UUIDs in the key records.
KeyChangeObserver::on_key_changes(&*client, changes).await?;

// Resolve: owners of keys held elsewhere, as location hints.
let hints = RemoteKeyLookup::find_remote(&*client, identities).await?;
```

Shut down with `client.close().await?`: it cancels the background work and
makes an incarnation-conditional offline publication.

## Rules for callers

- **Threading.** All state is single-threaded (`Cell`/`RefCell`, `Rc`). The
  client must be created, started and used on one thread, and `start()` must
  run inside a tokio `LocalSet` because it uses `spawn_local`.
- **Ordering.** `set_disks` before `start`. `on_key_changes` and
  `find_remote` wait for registration to finish (up to 10 s) and fail with a
  runtime error if it does not (transient: a later call succeeds once
  registration has). Registration is retried every second until it succeeds,
  the client is closed or fenced; `close` during the retries aborts them. Once the
  owner slot is claimed, each retry first refreshes the heartbeat and detects a
  replacement.
- **Errors.** `new` fails with `ValueError` on a non-numeric host, port 0, or
  an empty / over-long namespace. Store failures surface as runtime errors:
  a request that makes no progress for 3 s times out (timeouts are not
  retried); a key change for a device that is not a registered disk is an
  `InvalidArgument` (`ValueError`) error, checked for the whole batch before
  any write; a compare-and-set that keeps losing is abandoned after 32
  attempts; values are limited to 16 MiB.
- **Fencing.** If another incarnation of the same member name takes over the
  slot, this client stops publishing and its `close` does not overwrite the
  newer record.
- **Misses.** `find_remote` treats missing keys and empty lists as misses: such
  keys are absent from the returned hints, not errors. So are keys whose disks
  have no live owner (retired, offline, expired, unknown, replaced incarnation,
  or an unusable member record): such disks are skipped, as in the etcd
  provider; corrupt catalog records (malformed key or disk record) are errors.
  A malformed or rejected member record of one peer drops only that peer
  (logged once per distinct error) and discovery of the others continues; the
  peer returns once a valid record appears (a directory-rejected peer is
  retried on every poll).
- **Close.** `close` is idempotent. It waits at most 4 s for the offline
  publication and then reports a timeout error.
