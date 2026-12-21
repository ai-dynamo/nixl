# Peer channel

Agents reach each other through NIXL: requests and replies are binary messages
sent as NIXL notifications (UCX active messages) to the peer's NIXL agent. There
is no other connection and no listening port. A peer is known by its name and
its transfer metadata; both come from [ETCD discovery](etcdclient.md) or
`add_peer`/`update_peer`, and both sides need the other's metadata (an Agent
publishes its own, `info()["transfer"]`, when it calls `register_memory`). Requests are described
in [Peer RPC](rpc.md).

## Parts

- `PeerPool` is the directory of peers and their transfer metadata. `add_peer`,
  `update_peer`, `remove_peer` and ETCD discovery change it through
  `PeerDirectory`. It makes no connection; `Control` is told of every change.
- `Control` is the session layer on the Agent thread: HELLO, PING, reply matching,
  admission of incoming requests and the peer-gone handling below. It sends whatever
  message the caller encodes and returns the raw reply; it does not know the request kinds
  on the serving side either: the dispatcher converts an admitted message to an owned
  request, validates and serves it, and `Control` only checks the requester's incarnation
  around it.
- `PeerRpcClient` is the typed layer above it: it encodes the EXISTS/LOAD/STORE requests,
  checks their replies in one place (a non-success reply carries no results, a success with
  the wrong result count is `IO_ERROR`) and maps failures to the delivery states.
- `peer::wire` holds the message encoding.

## Identity

At startup the Agent creates one incarnation UUID. Its `LocalAgentInfo` holds the
name and this UUID; `info()` returns a copy with the current transfer metadata.
The same UUID is the ETCD `instance_id`, the instance in HELLO replies and in the
NIXL agent name (`<name>@<incarnation>`), which the transport reports as the
sender of every message.

## States

`get_peers()` reports `connecting` (no HELLO answered yet), `connected` (HELLO
answered, requests are sent) or `failed` (the peer refused, is unreachable or
gone; see below). Nothing is probed while no request is pending: a peer that died
silently shows up when the next request to it fails.

## Threads and shutdown

The Agent owns one tokio `current_thread` runtime on one OS thread; the pool, the NIXL channel
and discovery all run on it. Public Agent methods can be called
from any thread: they post work to the Agent thread and wait for the result,
or run directly when already on it. No lock is held while waiting.

Waking a thread blocked in epoll costs hundreds of microseconds on some hosts, so
the Agent thread does not block while work is outstanding. The Agent counts it
(`BusyCounter`, `stats()["outstanding_work"]`): a load, store or exists from
admission until its result is published, every in-flight NIXL transfer (local
disk and UCX) until its callback is dispatched, and every served peer request
until its reply is built. Each unit is an RAII token, so an error, a
cancellation or a dropped operation cannot leak a count. While the count is
positive the thread polls the context and pauses between empty polls. After the
count dropped to zero, or any handler ran, it keeps polling for
`loop_spin_tail_us` (`AgentConfig::loop_spin_tail`, default 300 µs) to catch the follow-up event, then blocks in
`run_one()`: an idle Agent uses no CPU, and `close()` ends the loop whatever the
count says. A busy Agent burns one core. An idle one wakes every
`net_control_idle_poll_us` (default 100) to receive NIXL notifications (see
below); these ticks do not count as activity and do not keep the thread awake.

`close()` stops discovery and the NIXL channel, closes
local storage, then lets the thread finish. Callers on other threads wait for
it and join the thread; a call from the Agent thread only starts shutdown.
Destroy the Agent from outside its thread after other callers are done.

## Messages

Peers exchange binary messages (`peer/wire.rs`)
as NIXL notifications (UCX active messages, `genNotif`/`getNotifs`) between their
NIXL agents; `Control` owns this channel on the Agent thread. A message
starts with a header (magic, protocol version, opcode, request ID, sender name,
sender instance); the opcodes are HELLO, HELLO_REPLY, PING, PONG, LOAD_BATCH,
LOAD_REPLY, EXISTS_BATCH, EXISTS_REPLY, STORE_BATCH, STORE_REPLY, DELETE_BATCH,
DELETE_REPLY, DISK_STATS and DISK_STATS_REPLY (numbers in [rpc](rpc.md)). The sender is the agent named by the transport. The channel needs the
peer's transfer metadata, which comes from the directory (ETCD or `add_peer`).
One Agent has one metadata, exported by `register_memory` (also with an empty list,
as pure owners do): until then the Agent publishes nothing, sends and answers no
HELLO and reads no notifications, so peers cannot reach it, and its own remote
operations fail at once with "register_memory must be called before remote
operations" (loads and stores with their own message).

Messages are taken from NIXL (`getNotifs`, which also progresses UCX: the Agent has no
NIXL progress thread) on every turn of the polling event loop and, while the thread
sleeps, by a timer every `net_control_idle_poll_us`.

HELLO: when a peer is added or updated, and its metadata is known, the Agent sends
the name it expects the peer to have, its own name, instance and
protocol version (currently 2). The peer answers HELLO_REPLY with its instance, or with
`WRONG_NAME` or `VERSION_MISMATCH`. The requester also checks the name in the
answer. A refused peer is unusable until its metadata changes. The side with
the lower version logs "peer X runs protocol vN, this node vM: upgrade". HELLO
and HELLO_REPLY keep their layout in every version, so that versions can tell each
other apart.

Loads, EXISTS and stores use their batch opcode and its reply. STORE_BATCH asks the owner to READ the values from the
requester's memory over NIXL; EXISTS_REPLY carries one status per identity.
A request is sent to a peer once its HELLO succeeded, names the peer's instance, and an owner
answers `not_ready` to a request for another incarnation. The request ID pairs a
reply with its request; a reply for an unknown ID (timed out) is dropped.

PING: while a request to a peer is unanswered for `ping_after_ms` (default 500), the
Agent sends it a PING (the peer answers PONG from its receive path, even while its
tasks are busy) and repeats this every `ping_after_ms`. A PONG missing for
`ping_timeout_ms` makes the peer gone.

An Agent holds at most 128 peers.

A peer is gone if it does not answer a HELLO or PING within `ping_timeout_ms` (default
2000), is removed, or if NIXL reports `NIXL_ERR_REMOTE_DISCONNECT`. Its pending
requests fail like a lost connection (`UNCERTAIN`, so direct-receive buffers and
staging slots stay quarantined). It then loses its imported
metadata (`invalidateRemoteMD`) and is greeted again after `ping_timeout_ms`, or at
once when its metadata changed (a new incarnation). On RDMA a dead peer is silent:
nothing but a missing answer tells.

A HELLO_REPLY that shows a different instance than the one known before (the peer restarted
and discovery announced it) fails the requests still pending to the old incarnation the same
way: nothing from the new incarnation can answer them, and its PONGs must not keep them
alive. A handshake abandoned by a caller (its future dropped during the HELLO) is reset so
that the next request starts it again.
