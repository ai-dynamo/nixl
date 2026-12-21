# Remote loads

A load that this Agent's disks cannot answer is fetched from other Agents. The
owner reads the value from its SSD into its staging DRAM with NIXL POSIX and
writes it over NIXL UCX into the requester's memory. Remote loads need the UCX plugin of NIXL. Without RDMA hardware UCX runs over TCP; see
[remote transfer](remote_transfer.md).

| Layer | Requester | Owner |
|---|---|---|
| Task | `LoadTask` → `RemoteLoader` | `TaskFactory::serve_remote_load` → `RemoteLoadServer` |
| Typed RPC | `PeerRpcClient::remote_load` | `PeerRequestDispatcher` (`PeerRequestHandler::serve_load`) |
| Payload | `RemoteTransfer` | `RemoteTransfer::write` |
| Metadata | published by `EtcdClient` or passed via `info()` | `TransferDirectory` (`PeerPool`) |
| Memory | caller buffers or `StagingPool` (`RECEIVE`) | `StagingPool` (`SERVE`) |

## Requester

`LoadTask` looks up the local index first; this is synchronous and cheap. The
identities it locates are read from local disks while, at the same time, every
other identity that may live elsewhere is fetched remotely. A located identity
whose local read fails (or that was removed after the lookup) is fetched
remotely afterwards. Remote candidates are the hinted Agents other than this
one, in hint order, or for unhinted identities the owners the metadata provider
lists. Without hints and provider there is no candidate. See
[hints and the metadata provider](remote_keys.md#hints-and-the-metadata-provider)
for how this compares with `batch_exists`.

`RemoteLoader` then works in rounds. Each round sends every pending identity to
its next candidate. Identities for one owner are packed into `LOAD_BATCH`
requests of at most 65,535 objects (the wire count limit) whose lengths, each rounded up
to 4096 bytes, fit one staging slot. Requests to different owners run
concurrently; requests to one owner are also sent concurrently (at most 32 in
flight per owner over all concurrent loads, `RemoteLoaderConfig::requests_inflight`), and the
owner's staging pool queues them first come first served. If the owner answers `no_space`
the request is sent again in halves, down to single objects.

An identity succeeds at the first owner that delivers it, and its result names
that owner. `not_found` moves it to its next candidate. It is `NOT_FOUND` when
every source consulted (local disks included) confirmed absence, and `ERROR`
otherwise: an unknown or unconnected peer, a lookup failure, a length mismatch,
an owner error or timeout.

### Receive modes

- `direct_receive=True` (default): the destinations are the caller buffers
  themselves. Every registered region is also registered with UCX for this.
- `direct_receive=False`: the requester waits for a staging slot, sends slot
  ranges as destinations and copies each delivered value into the caller buffer
  after the reply. Caller buffers are never exposed to owners, so a request
  without a reply quarantines a slot instead of keeping the batch `IN_PROG`.

Either way the owner writes exactly the value length; bytes past it, including
the 4096-byte padding of the caller buffer, are not touched.

## Owner

`RemoteLoadServer` serves one `LOAD_BATCH`:

1. Without disks (or staging or UCX) every object is `io_error`. Duplicate
   identities make the request `invalid_input`; padded bytes exceeding one slot
   make it `no_space` (NUMA pipelining can use multiple slots).
2. Locate the keys; misses are `not_found`. If nothing was found, reply.
3. Wait for a `SERVE` staging slot.
4. Split the located objects into groups that close once their cumulative padded length reaches
   `pipeline_group_bytes` (default 64 MiB; see [remote transfer](remote_transfer.md)) and, per
   group, read the values into the slot at 4096-byte aligned offsets in one
   local G3 batch. Local G3 reads a batch only if every item resolves, so a
   length mismatch fails the other objects of its group too (`io_error`).
5. As soon as a group is read, write its values to their destinations in one UCX
   request, while the other groups are still being read. A group whose read
   failed is not written. Groups complete in any order.
6. When every group is finished, reply with one status per object, then return
   the slot.

### Timeouts and buffer ownership

`load_timeout_ms` (`AgentConfig::load_timeout`, default 30000, `None` for no
limit) bounds each peer load request. The requester starts one deadline per
request: waiting for its receive slot counts, and a slot wait that expires
sends nothing and is `ERROR`. It sends a third of the remaining time as
`timeout_ms` and waits for the reply until the deadline.

The owner's budget is the offered `timeout_ms`, capped at a third of its own
`load_timeout_ms`; with neither it has no deadline. When the budget expires
while waiting for a slot, or before the UCX write starts, the affected objects
are `timeout` and nothing more is submitted. Reads and writes already submitted
always complete first, so the reply can arrive somewhat after the budget; the
other two thirds of the requester's time cover that. A reply therefore always
means that the owner stopped accessing the requester's memory.

A request that was sent but got no reply (connection lost, deadline expired)
leaves its destinations in doubt:

- staged receive: the staging slot is quarantined (`staging_quarantined_slots`) and the
  objects are `ERROR`; caller buffers were never exposed. The slot returns to the pool after a
  hold: the time UCX needs to complete or fail a transfer the owner posted (for RDMA
  `(UCX_RC_MLX5_RETRY_COUNT + 1) * UCX_RC_MLX5_TIMEOUT`, about 9 s with UCX's defaults, read
  from the environment when the pool is created; none for TCP) plus 5 s;
  `NIXL_SSD_POOLING_STAGING_QUARANTINE_SECS` sets the hold directly. After that a peer that is gone
  cannot write into it any more (the owner stops submitting at a third of the request's
  budget); a peer that still does would corrupt the slot's next use. Without the release a
  node whose peers keep dying loses its slots one by one until it can no longer serve.
- direct receive: the batch stays `IN_PROG` and keeps its buffer reservations
  and registration references (`direct_quarantined_handles`), because the owner
  may still write the caller buffers.

A request that never reached a connection (unknown or unconnected peer, full
channel) is simply `ERROR`.

## Staging

`StagingPool` is one anonymous mapping of `staging_slots * staging_slot_bytes`
bytes (defaults 8 × 32 MiB), page aligned and allocated once at construction.
It is registered with UCX, and with local G3 once the disks are ready.
`staging_slot_bytes` caps the length of an object that is loaded from, or stored to,
another Agent (the object is `ERROR`: the requester or the owner reports `no_space`). It does not limit local
disk I/O, which uses no staging slot and is limited only by the disk's data area
(`docs/store.md`, Admission).

`acquire(use, deadline)` suspends the calling coroutine until a slot is free,
first come first served; with a deadline it may return an empty lease. Owners
wait with their budget as deadline, requesters within their `load_timeout_ms`. While at least two
slots are usable, `RECEIVE` leases may hold at most all but one of them, so the
loads this Agent serves cannot be starved by its own outstanding loads. Serving
peer stores ([remote stores](remote_store.md)) takes `SERVE` slots too; there is no separate cap. A lease
returns its slot when destroyed; `quarantine()` retires it instead.

## Transfer metadata

Owners write with the transport and the requester's transfer metadata described
in [remote transfer](remote_transfer.md). Requesters register all their memory
in one `register_memory` call before loading, which exports and publishes the
metadata once. Requests carry no metadata: the owner looks up the requester's
latest announcement in its peer directory. Without one, or with outdated
metadata (an ETCD announcement still on its way), the located objects are
`io_error`; nothing waits for metadata.

## Tests

`crates/ssd_pooling/tests/remote_load.rs` runs owners and requesters in one process and checks every
receive mode byte for byte, with UCX's default transports; it also
covers missing metadata, a restarted requester and ETCD-announced metadata (with an
`etcd` binary on `PATH` or `NIXL_SSD_POOLING_ETCD_BINARY`).
