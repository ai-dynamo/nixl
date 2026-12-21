# Remote stores

`batch_store` can place an object on another Agent's SSD. The caller chooses the
destination with the object's `location_hints`; NIXL SSD Pooling picks no destination of its
own for hinted objects; objects without hints follow the
[placement policy](#placement-policy). See [stores](store.md) for local stores.

## Rules

- The destination is the **first** location hint; other hints are ignored for stores.
- This Agent first: local store. Another Agent first: remote store. A hint overrides the
  placement policy.
- No hints: the [placement policy](#placement-policy) chooses; by default (`ALWAYS_LOCAL`) a
  local store.
- An unknown, unconnected or failing destination is `ERROR`; there is no fallback to local
  disks and no retry on other hints.
- A successful result's `owner` names the Agent that stored the object (the hinted owner);
  failure owners are absent. The owner's per-object `FRAGMENTATION_FULL` and
  `CAPACITY_FULL` outcomes survive the reply, while the batch status is `ERROR`.
  Communicating peers use protocol version 2 and must be upgraded together;
  see [peer protocol compatibility](../crates/ssd_pooling/src/peer/README.md).
- The owner commits, announces the key to ETCD and calls *its* key-change callback. The
  requester calls its callback only for its own local stores.

## Placement policy

`placement_policy` (`{"type": ...}`, native `AgentConfig::placement`) chooses the node of
stores **without** location hints. Objects with any hint ignore it.

| Type | Behavior |
|---|---|
| `ALWAYS_LOCAL` (default) | this Agent's disks |
| `AUTO` | Automatic node selection; currently equivalent to `RR`; the algorithm is not part of the API contract |
| `RR` | round robin over this Agent and the peers connected at that moment |

`RR` is deliberately simple. One Agent-wide counter, starting at a random value, advances
for every unhinted object; the object goes to node `counter % n` of the nodes sorted by
name (this Agent included), where the peers are those with an established control
connection. When peers come and go the counter just keeps counting, so the rotation is
approximate. The policy does not look at free space: a selected remote owner without
space gives its per-object capacity or fragmentation outcome, with no fallback to other nodes. Without a UCX
transport (no remote storer) `AUTO` and `RR` store locally.

## Data path

The owner pulls: it reads the value with a UCX **read** from the requester's registered
memory into its own staging, then NIXL POSIX writes it to SSD. The requester's caller
buffers are the sources (registered with UCX by `register_memory` already), so a store
takes no requester staging slot. Owners already import requesters' transfer metadata for
loads ([remote transfer](remote_transfer.md)); stores use the same metadata, and the owner
needs the requester's announcement (ETCD or `add_peer`/`update_peer`) before it can read.

## Requester

`StoreTask` asks the Agent's `NodeSelector` (the placement policy, which also applies
the hint rules above) for the node of every object and splits the batch by it.

Both parts run concurrently and the results are
merged in input order. The Agent-wide rule of one nonterminal store per identity runs before
the split and covers remote stores too. A remote store does not look at the local index: the
owner decides about existing identities (the same length is `SUCCESS` without I/O, another
length is `ERROR`, as locally).

`RemoteStorer` (mirror of `RemoteLoader`) sends the remote part:

- Group by owner; chunk into `STORE_BATCH` requests of at most 65,535 objects (the wire count limit)
  whose 4096-padded lengths fit one staging slot (this Agent's slot size estimates the
  owner's).
- Owners are served in parallel, the requests to one owner one after another. On `no_space`
  the request is split in halves, down to one object. This is a top-level staging
  `no_space`, distinct from per-object persistent-storage space outcomes, which
  do not trigger splitting.
- An unknown or unconnected owner is `ERROR` without sending anything.

## Owner

`RemoteStoreServer` serves one `STORE_BATCH` (opcode 9, reply 10, see [rpc](rpc.md)):

1. Admit: no disks, staging or UCX: every object `io_error`; duplicate identities:
   `invalid_input`; more padded bytes than one slot:
   `no_space`; no transfer metadata of the requester: `io_error`.
2. Wait for a `SERVE` staging slot within the budget (else `timeout`).
3. UCX-read every source into the slot at 4096-aligned offsets in one request. A failed read
   is `io_error`; a read that completes after the budget is `timeout` and nothing is committed.
4. Zero the padding behind each value, then store from the slot with the Agent's `LocalStorer`
   (the same disk choice, existing-identity and retry rules as local stores; the NUMA
   preference is the Agent's `numa_node`). Local G3 accepts a value whose length is not a
   multiple of 4096 from the padded staging range, also with direct I/O.
5. Announce to ETCD and notify the key-change observer (inside `LocalStorer`), then reply.
6. Return the slot.

## Timeouts and source-buffer safety

`store_timeout_ms` (`AgentConfig::store_timeout`, default 300000, 1–2147483647 or `None` for
no limit) bounds each peer store request; stores are less latency critical than loads, so the
default is ten times `load_timeout_ms`. The requester starts one deadline per request and
offers a third of it as `timeout_ms`; the owner's budget is that value, capped at a third of
its own `store_timeout_ms`. When the deadline expires without a reply the objects are `ERROR`
and the batch is terminal, so the caller may reuse the sources.

That is safe because **the owner commits to SSD only if its UCX read completed within its
budget**. The budget starts after the request arrived and is at most a third of the
requester's remaining time, so a committed value was read completely before the requester's
deadline; a read that completes late is discarded. Stores therefore need no `IN_PROG`
quarantine (unlike direct-receive loads), since the owner only reads requester memory. The
cost: an owner may commit and announce a value whose requester reported `ERROR`. `ERROR`
means "unknown", not "absent". A request that never reached a connection is `ERROR` at once.

## Tests

- Unit tests (no NIXL) in `task/store.rs`, `task/requester/storer.rs` and
  `placement/node_selector.rs`: routing by the selector with a scripted remote storer, a
  failing selected owner, the hold of the sources after a lost request, `RR`/`AUTO` rotation
  and hinted objects bypassing the policy.
- `crates/ssd_pooling/tests/peer_transfer.rs`: UCX reads, including re-import of restarted
  requesters' metadata.
- `crates/ssd_pooling/tests/remote_store.rs` (UCX): store on R with hint O, value on O's disk, load
  back and compare bytes; existing identity (same length `SUCCESS`, another `ERROR`); unknown
  and unconnected owners; mixed batches; missing requester metadata; `no_space` splitting; owner
  budget expiry commits nothing.
- `tests/test_api.py` (Python): `store_timeout_ms` and `placement_policy` validation;
  `tests/test_store_load.py` `RemoteStoreTest`: two Agents, store with hint, load back.

## Limitations

- Placement does not consider load or free space, and has no fallback between nodes or hints.
- `STORE_BATCH` has no cap on the `SERVE` slots used by stores.
