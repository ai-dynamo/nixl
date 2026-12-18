# Peer RPC

Agents send requests to each other over the NIXL notification channel (see
[Peer channel](peerconnection.md)). The wire format exists only in the peer layer
(`peer/`). Tasks (`task/`) work with plain Rust values.

| Layer | Client side | Server side |
|---|---|---|
| Tasks, plain values | `ExistsTask`, `LoadTask`, `RemoteLoader`, `RemoteStorer` | `TaskFactory` → `exists_local`, `RemoteLoadServer`, `RemoteStoreServer` (behind `PeerRequestHandler`) |
| Typed requests, outcomes | `PeerRpcClient` | `PeerRequestDispatcher` (validation) |
| Requests, replies, PING | `Control` (`peer/control.rs`) | `Control` |
| Binary messages | `peer::wire` | `peer::wire` |

## Wire format

See `crates/ssd_pooling/src/peer/wire.rs` for the layout. Every message starts with
a header: magic, protocol version, opcode, request ID, sender name, sender instance.
A reply carries the request ID of its request. The sender is the NIXL agent that
the transport names, so a message cannot claim another sender. Messages of another
protocol version are not decoded, except HELLO and HELLO_REPLY, whose layout never
changes so that peers of different versions can tell each other.

`DELETE_BATCH` has the body of `EXISTS_BATCH`. `LOAD_BATCH`, `STORE_BATCH`, `EXISTS_BATCH` and `DELETE_BATCH` carry a trace block after the target
instance: a flags byte (bit 0: a trace context follows, bit 1: sampled), a 16-byte trace id
and an 8-byte span id, 25 bytes in every request, zeros without a context. It is the
requester's CLIENT span `rpc <opcode>`, and the owner's SERVER span (`nixl.ssd_pooling.serve_load`,
`serve_store`, `serve_exists`) is its child; an owner makes no span for a request without a
sampled context. Each `LOAD_BATCH` and `STORE_BATCH` object ends with an 8-byte span id, the
requester's span of that key (zeros: none), so that the owner's per-key spans can hang below
it. The peer protocol version is 2. HELLO and HELLO_REPLY keep their layout in every version, so
peers of different versions can detect the mismatch (`VERSION_MISMATCH`); other messages of
another version are not decoded. All Agents of a cluster must run the same protocol version
(see [peer protocol compatibility](../crates/ssd_pooling/src/peer/README.md)).

`DISK_STATS` (`SsdPoolingAgent::disk_capacity`) carries the target instance and the trace block
and no objects. Its reply, `DISK_STATS_REPLY`, is `status | sampled_at_ms | count | disks`;
each disk holds its device id, UUID, generation, status (`ok` 0, `failed` 1), `unit_bytes` and the
counters capacity, used, reserved, free, pending reclaim and live records. A failed disk keeps its
identity and reports 0 for the counters (`free = 0` means unusable, not full; check the status).
The count is at most 1024 and the UUID and generation texts at most 64 bytes; a larger reply is
malformed. The owner works on a request for at most 2 s; a busy owner answers `BUSY`, which the
requester reports as unreachable. A peer that does not implement these opcodes drops the message and the requester gets no reply, so a timeout can also mean a peer without `DISK_STATS` support.

## Client: how a request is sent

Example: `exists_local` asks peer `B` whether it has some keys.

1. **Task.** `ExistsTask::check_hinted_peers` calls
   `PeerRpcClient::exists("B", identities)` and gets back one `QueryStatus` per
   identity.
2. **Typed request.** `PeerRpcClient::exists` calls
   `Control::exists("B", ...)` with `DEFAULT_PEER_REQUEST_TIMEOUT` (2 s).
3. **Ready.** `Control` waits until B answered a HELLO (sending one if due;
   this is not part of the request's timeout) and learns B's instance. A peer
   without metadata, refused, or gone throws `RequestError::NotSent`.
4. **Send.** It creates a request ID, registers the pending request (deadline,
   one-slot reply channel), sends the message to B's NIXL agent as a notification and
   waits.
5. **Reply.** Incoming notifications are taken from NIXL on every loop turn
   (the reactor polls every NIXL agent). A reply is matched to its pending request by ID, sender and
   instance; a reply that matches nothing (timed out) is dropped.
6. **Decode.** `Control` turns the reply into statuses. A reply that is not a
   well-formed success becomes `ERROR` for every identity.

A request unanswered for `ping_after_ms` makes the Agent PING B (answered from B's
receive path even while its tasks are busy); no PONG within `ping_timeout_ms` makes
B gone and fails all its pending requests. A deadline that expires fails only its
request.

## Server: how a request is handled

1. **Receive.** `Control::on_message` decodes the message; garbage and wrong
   senders are dropped.
2. **Check.** The message must name this Agent's instance as target, else the
   reply is `NOT_READY`: it was meant for an earlier run. More than 128 requests in
   service are answered `BUSY`.
3. **Dispatch.** the `PeerRequestHandler` methods `serve_exists`, `serve_delete`, `serve_load`, `serve_store` and `serve_disk_stats`, called by `PeerRequestDispatcher`,
   after it validated the request (`INVALID_INPUT` otherwise); the handler is the `TaskFactory`.
4. **Reply.** The reply is sent to the requester's NIXL agent, using the requester's
   transfer metadata from the directory. A handler that threw answers `IO_ERROR`.

## Opcodes

The opcode is one byte of the header; an opcode that is not listed is malformed. Numbers are
stable: a new RPC takes the next free pair. `Opcode` in `peer/wire.rs` is the source.

| Opcode | Name | Reply | Body |
|---|---|---|---|
| 1 | `HELLO` | 2 | target name (layout never changes between versions) |
| 2 | `HELLO_REPLY` | | handshake status |
| 3 | `PING` | 4 | none |
| 4 | `PONG` | | none |
| 5 | `LOAD_BATCH` | 6 | target instance, trace, objects |
| 6 | `LOAD_REPLY` | | status, one status per object |
| 7 | `EXISTS_BATCH` | 8 | target instance, trace, identities |
| 8 | `EXISTS_REPLY` | | status, one status per identity |
| 9 | `STORE_BATCH` | 10 | target instance, trace, objects |
| 10 | `STORE_REPLY` | | status, one status per object |
| 11 | `DELETE_BATCH` | 12 | like `EXISTS_BATCH` |
| 12 | `DELETE_REPLY` | | status, one status per identity |
| 13 | `DISK_STATS` | 14 | target instance, trace |
| 14 | `DISK_STATS_REPLY` | | status, `sampled_at_ms`, disks |

## Current RPCs

| Opcode | Client call | Server task | Request | Reply |
|---|---|---|---|---|
| `EXISTS_BATCH` | `PeerRpcClient::exists` | `exists_local` | target instance, identities (max 65,535) | status, one status per identity (`SUCCESS`, `NOT_FOUND`, `INVALID_INPUT`, `IO_ERROR`) |
| `LOAD_BATCH` | `PeerRpcClient::remote_load` | `RemoteLoadServer` | target instance, optional owner budget, 1–65,535 objects (identity, destination address and length) | status, one status per object; whole-request `NO_SPACE`, `INVALID_INPUT`, `NOT_READY`, `BUSY` |
| `DELETE_BATCH` | `PeerRpcClient::delete` | `LocalDeleter` | like `EXISTS_BATCH` (identities, max 65,535) | status, one status per identity (`SUCCESS` deleted, `NOT_FOUND`, `INVALID_INPUT`, `IO_ERROR`); sent after the owner's metadata update, reply timeout 30 s; see [Delete](delete.md) |
| `DISK_STATS` | `PeerRpcClient::disk_stats` | `serve_disk_stats` | target instance only | status, `sampled_at_ms`, one entry per disk; owner budget 2 s; see above |
| `STORE_BATCH` | `PeerRpcClient::remote_store` | `RemoteStoreServer` | like `LOAD_BATCH`, with the source of each object | like `LOAD_BATCH` |

Public batches have no fixed object-count limit. Load/store requests split by staging
capacity and the wire count; exists queries split by the wire count. A request carries at
most 65,535 objects (the wire count limit). Peers must run the same protocol version.

`LOAD_BATCH` waits for its reply up to the requester's `load_timeout_ms` (default
30 s, or without limit) instead of 2 s and offers the owner a third of that as its
budget. It distinguishes a request that never left (`RequestError::NotSent`) from one
that got no reply, because the owner may still write the destinations of the latter.
See [Remote loads](remote_load.md). `STORE_BATCH` likewise waits up to the requester's
`store_timeout_ms` (default 300 s); see [Remote stores](remote_store.md).

## Adding a new RPC

Say the new RPC is `FOO`.

1. **Wire.** Add the opcode(s) and the body layout to `peer/wire.rs` (with a codec unit test
   in the same file).
2. **Server task.** In `task/`, write the task with native argument and result
   types and a `TaskFactory` method that runs it.
3. **Server handler.** Add `serve_foo` to `PeerRequestHandler` (implemented by
   `TaskFactory`), the validation and call in `PeerRequestDispatcher`, and the case in
   `Control::serve`.
4. **Client call.** Add `foo` to `Control` (via `exchange`) and
   `PeerRpcClient`, which decides what a failure or malformed reply means.
5. **Caller.** The task that needs the RPC calls the new `PeerRpcClient` method.
6. **Test and document.** Add a test with two Agents in one process
   (`crates/ssd_pooling/tests/peer_rpc.rs`, harness in `tests/peer_common`) and a row to the table
   above.
