# `agent`

`SsdPoolingAgent` is the public facade of the crate: one agent stores, loads and
queries objects (key + namespace -> bytes) on local disks and on peer agents,
moving data between caller-owned memory regions and the storage backends.

The submodules (`admission`, `capacity`, `operations`, `regions`, `core`, `gauges`) are
internal. Callers only use `SsdPoolingAgent` plus the types from `crate::types`
(`AgentConfig`, `ObjectDescriptor`, `BufferDescriptor`, `PeerEndpoint`,
`TransferHandle`, ...).

## Lifecycle

```rust
use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{AgentConfig, BufferDescriptor};

let agent = SsdPoolingAgent::new(config)?;        // validates the config, starts the agent thread
agent.register_memory(&[BufferDescriptor {    // exactly once, before any transfer
    address: base, length: len, device_id: 0, numa_node: None,
}])?;
// ... transfers ...
agent.close("CLEAN")?;                        // or "DISCARD"
```

* `register_memory` registers every memory region that later transfers will
  read from or write to. It may be called once; an empty slice is allowed.
  Every `ObjectDescriptor::buffer` must lie inside a registered region.
* `info()` returns the local name, incarnation and (after registration) the
  `TransferMetadata` that peers need in order to reach this agent.
* `close(mode)` accepts `"CLEAN"` or `"DISCARD"`, is idempotent, waits until
  outstanding work has drained and joins the agent thread. Dropping the agent
  calls `close("CLEAN")`.

## Batches

`batch_store`, `batch_load`, `batch_exists` and `batch_delete` admit a batch of objects and
return a `TransferHandle` immediately; the work runs on the agent thread.
A batch has no fixed object-count limit. Store/load require at least one object;
`batch_exists` and `batch_delete` (buffers ignored, see `docs/delete.md`) also accept an empty batch.
The second argument is a W3C `traceparent` string (empty for a new trace).

```rust
let objects = vec![ObjectDescriptor {
    key: b"k1".to_vec(),
    namespace: String::new(),
    buffer: Some(BufferDescriptor { address: base, length: 4096, device_id: 0, numa_node: None }),
    location_hints: vec![],            // owners to try first (loads / exists)
}];

let h = agent.batch_store(&objects, "")?;
while agent.poll(h)? == TransferStatus::InProg {
    std::thread::sleep(std::time::Duration::from_millis(1));
}
let result = agent.get_results(h)?;    // BatchResult { status, objects, .. }
agent.release(h)?;                     // frees the handle
```

* `poll` and `get_results` read shared state and never block on the agent
  thread. `get_results` fails while the batch is still `InProg`.
* Every handle must be `release`d once the batch is terminal; unreleased
  handles count against the in-flight limit and make later admissions fail.
* `cancel(h)` is only honoured by `batch_exists`; stores, loads and deletes run to
  completion.
* `batch_load` buffers of in-flight loads must not overlap each other; the
  buffer memory must stay valid and untouched until the batch is terminal.
  A load that could not be settled leaves its handle in progress and its
  buffers reserved; this is reported by `stats()`.

## Peers

```rust
agent.add_peer("node-b", PeerEndpoint { transfer: meta_b })?;
agent.update_peer("node-b", new_endpoint)?;   // replace the endpoint
let peers = agent.get_peers()?;               // BTreeMap<String, PeerInfo> with state
agent.remove_peer("node-b")?;                 // unknown owners are harmless
```

Loads and exists queries consult peers named in `location_hints` and, when the
config provides a key lookup (etcd, tcpstore or callback), the owners it returns.

## Disk capacity

```rust
let all = agent.disk_capacity(None, Duration::from_secs(2))?;          // this agent + every peer
let some = agent.disk_capacity(Some(&["node-b".to_owned()]), Duration::from_secs(2))?;
match &all["node-b"] {
    DiskCapacityEntry::Disks(p) => for d in &p.disks { /* d.free_bytes of d.disk_uuid */ },
    DiskCapacityEntry::Unreachable { reason } => { /* capacity unknown, not free */ }
}
```

Returns `BTreeMap<String, DiskCapacityEntry>` keyed by agent name. Each answering agent
reports its own disks (`DiskCapacity`), so no metadata provider is needed: the peers are those
of `get_peers()` (`add_peer`, etcd or tcpstore). The local agent is answered from its own
allocator without a request; the peers are asked in parallel with one small `DISK_STATS`
message each (see `peer/README.md`), `timeout` bounding each answer.

* A peer that is `connecting` or `failed`, or not in the pool, is `Unreachable` and nothing is
  sent to it; so is one whose request is not sent or not answered in time. Its capacity is
  unknown. A reply of another incarnation than the one the request addressed is never
  accepted (the owner answers `NOT_READY`, which is also `Unreachable`).
* `PeerDisks` holds the agent's `incarnation`, the owner's wall clock `sampled_at_ms` (display
  only), this host's `received_at_ms` and `age_ms` (arrival to return of the call, monotonic).
  `(agent, incarnation)` names one process; `disk_uuid` + `generation` the disk across restarts.
  `device_id` is local to its agent.
* Values are multiples of the disk's `unit_bytes` and cover the data area only (not the header
  or record table): `used + reserved + free == capacity`. `used_bytes` counts whole extents.
  `free_bytes` is not a promise that a value fits (it needs one contiguous run).
  `pending_reclaim_bytes` is 0 until a removal frees lazily. A `Failed` disk (marked failed after
  an I/O error) keeps `device_id`, `disk_uuid` and `generation`; its capacity, used, reserved, free
  and live records are 0: `free_bytes == 0` there means *unusable*, not *full*, so clients check
  `status` first. A device the owner does not know has no entry.
* A busy owner (`MAX_SERVED_REQUESTS` reached) refuses: `Unreachable("refused by the peer:
  busy")`. A peer that does not know the opcode ignores it, so `"timed out"` can also mean an
  unsupporting peer (no capability check in HELLO). The owner works on a request for at most 2 s, which bounds the wait
  for the requester's metadata import.
* Like every peer request, the owner serves it only if its own pool holds the requester's
  metadata (`add_peer` on both sides, or a provider); otherwise it stays unanswered and the
  entry becomes `Unreachable` after `timeout`.
* Advisory snapshot: no reservation; stores, removals and eviction change it at any time, and it
  is not consistent across disks or peers. It changes no placement or eviction decision.
* Blocks the caller until all answers or timeouts; not callable from the agent thread.

## Errors and threading

* All methods take `&self`; `SsdPoolingAgent` is `Send + Sync` and may be shared
  between threads.
* Peer calls and `register_memory` run on the agent thread and block the calling
  thread until it answers. `close` called from the agent thread itself (inside a
  callback) only starts the shutdown and returns; from any other thread it waits.
* Errors are `crate::error::Error`. Invalid arguments (bad keys, overlapping or
  unregistered buffers, empty store/load batches, bad endpoints) are reported
  at admission, before any work starts. After `close`, admission fails. With
  `replay_existing_keys`, admission also fails until the replay of the existing keys has been
  delivered.
* `stats()` returns an `AgentStats` snapshot with eight fields: retained handles,
  in-progress batches, registered regions, free and quarantined staging slots, direct-receive
  quarantined handles, key-change callback errors and outstanding work.
* `checkpoint()` persists the current local index on every local device and waits for
  completion. It succeeds immediately without disks and fails if a device cannot checkpoint, the
  agent is closing or closed, or it is called from the agent thread.
