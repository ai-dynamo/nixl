# `peer` – peer control channel

Request/reply messaging between agents ("peers") on top of NIXL notifications. It carries
five requests to the *owner* of a value: `EXISTS_BATCH` (which identities do you have?),
`LOAD_BATCH` (write your values into my memory), `STORE_BATCH` (read values from my
memory and keep them), `DISK_STATS` (how full are your disks?) and `DELETE_BATCH` (forget
these identities). The bulk data itself moves through `transport` (`RemoteTransfer`); this
module only moves the small control messages, tracks which peers are reachable and applies the
delivery rules.

| Item | Role |
| --- | --- |
| `pool::PeerPool` | Directory of known peers and their transfer metadata. |
| `control::Control` | The session layer of one agent: HELLO handshake, PING/PONG liveness, request/reply matching, admission of incoming requests. It knows no request types: `Control::call` sends a message built by the caller and returns the raw reply, and incoming requests are handed to the dispatcher after admission. |
| `rpc_client::PeerRpcClient` | The typed layer: builds the `exists`/`delete`/`remote_load`/`remote_store`/`disk_stats` messages, checks their replies (one place), and adds tracing and delivery semantics. `exists_with_timeout` takes an explicit reply timeout. |
| `dispatcher::PeerRequestDispatcher` | Owns the request kinds on the serving side: `accept` turns a decoded message into an owned request (`Accepted`), whose `run` validates it and calls the `PeerRequestHandler`; `Control` sees only its reply opcode, deadline and reply parts. |
| `wire` | Binary codec of the messages (`#[doc(hidden)]`, used by tests that speak the protocol directly). |

## Setting up a node

Everything below runs on the agent thread (`!Send`; `Rc`-based). Build the pool, the
channel and the dispatcher once, then start the channel.

```rust
let pool = PeerPool::new("node-a");                       // Rc<PeerPool>
let control = Control::new(
    rt,                    // &AgentRuntime
    transfer.clone(),      // RemoteTransfer
    pool.clone(),
    "node-a",              // own name
    incarnation,           // unique per agent start
    ControlConfig::default(),
);
let handler: Rc<dyn PeerRequestHandler> = my_task_layer;  // owner-side logic
control.start(Rc::new(PeerRequestDispatcher::new(handler, busy)));
let rpc = PeerRpcClient::new(control.clone());
```

`ControlConfig` holds `ping_after` (silence before a PING, default 500 ms),
`ping_timeout` (time to answer a PING/HELLO, default 2 s) and `version` (protocol version
spoken). `Control::start` hooks into the pool and the transfer layer and greets every peer
already in the pool; nothing is polled before it. Calling it twice, or after `stop`, does
nothing.

## Registering peers

```rust
pool.add_peer("node-b", endpoint)?;      // PoolError::AlreadyExists if present
pool.update_peer("node-b", endpoint)?;   // new metadata; the channel re-greets the peer
pool.remove_peer("node-b")?;             // pending requests to it fail
let peers = pool.get_peers()?;           // BTreeMap<String, PeerInfo>, with connection state
```

The pool opens no connections. A change makes the `Control` start a HELLO exchange with
the peer in the background. Owner names must be non-empty, at most 1024 bytes and not the
agent's own name; at most 128 peers; the endpoint must name a transfer backend. Violations
return `PoolError::Invalid` / `Capacity`; once the agent is closed every call returns
`PoolError::Closed`. `PoolError` converts into `crate::Error`.

`control.state_of(peer)` is `"connected"`, `"failed"` (refused, unusable or gone) or
`"connecting"`; `control.connected_peers()` lists the peers whose HELLO succeeded.

## Calling a peer

```rust
let statuses: Vec<QueryStatus> =
    rpc.exists("node-b", &identities, &trace).await?;        // 2 s reply timeout

let outcome: RemoteLoadOutcome =
    rpc.remote_load("node-b", &request, Some(Duration::from_secs(5))).await;
let outcome: RemoteStoreOutcome =
    rpc.remote_store("node-b", &request, None).await;
```

Calls wait for the HELLO with the peer first. `exists` returns
`Err(RequestError::NotSent(_))` when the request never left (no metadata, HELLO refused or
failed, send failure, channel closing) and `Err(RequestError::NoReply(_))` when it was sent
but no reply arrived (timeout, peer gone, channel stopped).

`delete(peer, &identities, &trace)` (30 s reply timeout) asks the owner to forget the
identities and returns one `QueryStatus` per identity, with the same `RequestError`s as
`exists`.

`disk_stats(peer, &trace, timeout)` asks for the space accounting of the peer's disks and
returns `(DiskReport, incarnation)` or `DiskStatsError`: `Request(NotSent | NoReply)` or
`Refused(status)` (the owner answered `NOT_READY`, `BUSY` or `IO_ERROR`). The request is read-only
and idempotent.

`remote_load` and `remote_store` return an outcome whose `delivery` is `Replied`,
`NotSent` or `Uncertain`:

* `NotSent`: nothing happened on the owner; retry or fail at once.
* `Uncertain` (no reply): the owner **may still be writing into or reading from your
  memory**. Keep the destination (load) or source (store) buffers registered and reserved
  until the reply timeout has been given up for good.
* `Replied`: per-object `PeerStatus` results are in `reply`; a non-success overall status
  carries no per-object results, and a success with a wrong result count is reported as
  `IoError`.

A request unanswered for `ping_after` makes the channel PING the peer; no PONG within
`ping_timeout` declares the peer *gone*: pending requests fail with `NoReply`, imported
metadata is dropped and a new HELLO follows after `ping_timeout` (immediately if the pool
metadata changed). A HELLO answered with a protocol-version or name mismatch marks the peer
unusable, and its requests fail with `NotSent`.

A HELLO reply naming a different instance than before means the peer restarted: requests
still waiting for the old incarnation fail with `NoReply` at once, like a lost connection.

## Serving requests

Owner-side logic implements `PeerRequestHandler`:

```rust
impl PeerRequestHandler for MyTaskLayer {
    fn serve_exists(&self, ids: Vec<ObjectIdentity>)
        -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> { Box::pin(async move { /* ... */ }) }
    fn serve_delete(&self, ids: Vec<ObjectIdentity>)
        -> LocalFut<'_, HandlerResult<Vec<QueryStatus>>> { Box::pin(async move { /* ... */ }) }
    fn serve_load(&self, r: RemoteLoadRequest)
        -> LocalFut<'_, HandlerResult<RemoteLoadReply>> { /* ... */ }
    fn serve_store(&self, r: RemoteStoreRequest)
        -> LocalFut<'_, HandlerResult<RemoteStoreReply>> { /* ... */ }
    // optional: fn own_budget(&self, store: bool) -> Option<Duration>
    // optional: fn serve_disk_stats(&self) -> LocalFut<'_, HandlerResult<DiskReport>>  (default: IO_ERROR)
}
```

`LocalFut` is a boxed `!Send` future and `HandlerResult<T>` is `Result<T, String>`; an
`Err` becomes `IO_ERROR` on the requester. `DISK_STATS` carries only the target incarnation and the trace block; its reply is
`status | sampled_at_ms | disks`, each disk with its identity, status, `unit_bytes` and the byte counters
(`protocol::DiskReport`, `types::DiskCapacity`). A peer that does not know the opcode drops it as
malformed and the requester sees `NoReply` after its timeout (so "timed out" can also mean an
unsupporting peer; the opcode is not version-gated). The owner gives a request 2 s (`DISK_STATS_BUDGET`), covering the wait for the
requester's metadata. Count (1024) and text lengths (64 bytes) are bounded by encoder and decoder.

The peer protocol version is 2. Successful STORE_REPLY messages carry per-item
`fragmentation_full` and `capacity_full` statuses. HELLO rejects mismatched
versions, so communicating peers must run the same version. Unexpected space
statuses in other reply contexts are rejected as malformed.

The dispatcher rejects malformed requests
(empty batches, invalid identities, zero address or length, oversized batch or timeout)
with `INVALID_INPUT` before the handler runs, and counts each request in service on the
`BusyCounter`. At most 128 requests are served concurrently; further ones are answered
`BUSY`. Both early answers are sent before the request is converted to owned values;
after that `Control` checks that the requester's metadata still belongs to the sending
incarnation, lets the dispatcher run the request, and checks again before replying. That
second wait is bounded by `ping_timeout`, counted from when the reply is ready (not from
the request's owner deadline, which the handler has usually just reached); when it
expires the reply is dropped and the requester's own timeout ends its wait.

## Protocol value types (`peer::protocol`)

The plain data of the protocol: `load` (`RemoteLoad*`, `PeerStatus`, `Delivery`, the owner budget
and deadline) and `store` (`RemoteStore*`, timeouts). They are re-exported flat from
`peer::protocol`.

A peer **load** asks an owner to write whole values straight into DRAM the requester
registered; a peer **store** asks the owner to read whole values from it.

```rust
let req = RemoteLoadRequest {
    requester: "A".into(),
    objects: vec![RemoteLoadObject {
        identity: ("ns".into(), b"key".to_vec()),   // ObjectIdentity
        address: dst_addr,                           // requester DRAM
        length: value_len,                           // exactly the value length
        parent_span: [0; 8],
    }],
    timeout: Some(Duration::from_secs(10)),          // the owner's budget
    ..Default::default()
};
```

* A wire request carries at most 65,535 objects (the `u16` count field). Larger
  public batches are split internally. Identities are valid if the key is 1..=256 ASCII
  bytes and the namespace matches `[A-Za-z0-9,.:_-]*`. Timeouts are bounded; the store
  timeout defaults to 300 s.
* The owner is offered a third of the requester's remaining time as its budget, counted
  from when the owner decoded the request.
* `PeerStatus` is the status of the peer API with wire codes 0..=10; `text()` is its
  name on the wire. `RemoteLoadReply` / `RemoteStoreReply` carry a whole-request status
  plus one `PeerStatus` per object. Defaults are `IoError`, so a reply that was never
  filled in reads as a failure.
* An owner replies a non-`Success` whole-request status only if it has not written into
  the requester's memory yet; after a write was issued, failures are per object under
  `Success`.
* `Delivery` in `RemoteLoadOutcome` / `RemoteStoreOutcome` tells the requester what it
  may do with its buffers: `NotSent` (the owner cannot touch them), `Uncertain` (sent,
  no reply: the owner may still access the buffers, keep them registered and
  allocated) or `Replied` (the owner is done; `reply` is meaningful).

## Threading and lifetime

* All types except the codec are `!Send`; use them only on the agent thread. `Control` and
  `PeerRpcClient` are cheap to clone.
* Incoming notifications are delivered by the agent reactor (every turn while busy, every
  idle poll tick otherwise), so a stalled reactor delays replies and triggers PINGs.
* Request ids start at a random value, so a late reply meant for an earlier incarnation of
  the same agent name does not match a new request.
* Dropping all clones of the `Control` ends the channel; the pool and transfer hooks hold
  weak references only.
