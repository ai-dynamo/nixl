# ETCD client

For a job-scoped alternative that needs no PyTorch in Agents, see the
[TCPStore provider](tcpstore.md).

`SsdPoolingAgent` creates and owns an `EtcdClient` (`crates/ssd_pooling/src/etcd`, see its
[README](../crates/ssd_pooling/src/etcd/README.md)) when an etcd metadata provider is configured. The
client lives on the Agent thread and borrows the Agent's immutable `LocalAgentInfo` and a
`PeerDirectory` implemented by `PeerPool`.

- `EtcdClient` (`client.rs`) publishes local status and heartbeats, watches membership, and
  expires stale peers. It translates membership changes into `PeerDirectory::add_peer`,
  `update_peer` and removal calls.
- `HttpClient` (`http.rs`) handles HTTP requests and streaming watches (hyper), including
  deadlines and replica failover. It randomly selects an initial endpoint and retains it while
  healthy. Requests reuse a small pool (8) of idle HTTP/1.1 keep-alive connections to that
  replica (`TCP_NODELAY`). A pooled connection that the server closed before sending any
  response byte is retried once on a fresh connection; timeouts, cancellation and HTTP errors
  are never retried. The pool is flushed on any failure of a pooled connection, on replica
  switch and on close. Each watch uses its own connection.
- `DiskCatalog` (`catalog.rs`) is the Agent's write side of the disk catalog: disk IDs per disk
  UUID, `diskid-lookup` records and `keyloc` announcements (see [remote keys](remote_keys.md)).
  `EtcdClient` owns one, calls it after registration and at close, and forwards `set_disks()`
  and key changes to it.
- `PeerPool` manages the resulting peer connections independently of etcd.

Publication, discovery and expiry run as local tasks on the Agent's single-threaded runtime.
Discovery reads a prefix snapshot, then watches from the next revision. After a watch failure,
it refreshes the snapshot and reconciles membership. Directory calls run directly on the Agent
thread. On close, the Agent stops the client and drains pending tasks before dropping its
dependencies.

Membership uses `<PF>/ssd_pooling/client-status/<NAME>`, where `PF` comes from
`NIXL_ETCD_NAMESPACE` and defaults to `/nixl/agents`. Each Agent publishes its
endpoint, online/offline status, heartbeat timestamp and `instance_id`, and
while online, once memory is registered, its transfer metadata (`"transfer":
{"backend", "metadata": base64}`, see [remote transfer](remote_transfer.md)); all
Agents watch the prefix. Registration publishes at once, otherwise every 300 s. After registering, the client
also publishes the Agent's disks and announces stored keys (see [remote keys](remote_keys.md)).
Discovery passes peers' metadata to the peer pool. The instance ID is the startup UUID shared with the
peer protocol. Conditional writes prevent an older incarnation from overwriting
its replacement.

## Key publication: lifetime assumption and caller precondition

The `KeyChangeObserver` implementation (`on_key_changes`) writes `keyloc/<ns>/<key>` with a `mod_revision`
compare-and-swap per key, which serialises concurrent writers of the same key (several Agents
hold the same key on different disks). It does **not** check the Agent's `diskid-lookup`
record, so publication is not fenced against a replacement incarnation.

- Process-lifetime assumption: a second incarnation of an Agent with access to the same disks
  may start only after the first one is dead, i.e. no longer publishes metadata events. No
  exclusive lock is taken (not possible with NIXL); the assumption is documented, not enforced.
  If it is violated, the old process can leave stale `keyloc` entries (false hints for keys the
  new incarnation does not hold, or dropped IDs for keys it does), which readers see as false
  hits or misses. Lookups still resolve owner liveness (disk record, then member record), so a
  dead owner is never returned.
- Caller precondition: every key change names a registered disk of this Agent. Callers
  (local storer, LRU disk reclaimer, replay) must not publish keys of failed or cleaned-up
  disks. The catalog does not validate this; an unknown device throws a `ValueError`.
  The same precondition is documented on `KeyChangeObserver::on_key_changes`; TCPStore makes
  the same lifetime assumption.

### Batched key updates

The observer applies a batch of key changes in order, in chunks of at most 64 distinct
`keyloc` keys (a key that repeats in the batch starts a new chunk, so later changes see
earlier ones). A chunk needs one `/v3/kv/txn` for the current location sets (only when it
removes keys; stores assume new keys) and one `/v3/kv/txn` with a `mod_revision` compare and a
put or delete per changed key. If a concurrent writer changed any of them, the failed
transaction returns the current sets (failure branch) and the chunk is recomputed and retried;
after 4 conflicting attempts the keys are settled one at a time. A chunk has at most 64
compares and 64 operations (etcd's default `--max-txn-ops` is 128 per list; an operator who
lowers it below 64 breaks batching). A chunk is closed once it holds 128 KiB of key text, so
it holds that plus at most one more key. Each key is sent about 5 times (compare, put,
failure range, removal read; base64), roughly 700 KB at the budget, under etcd's default
1.5 MiB `--max-request-bytes`. The fallback to single keys logs one line per chunk. Compared with
one transaction per key (two for removals), 128 stores take 2 instead of 128 round trips.
