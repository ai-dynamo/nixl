# `transport`

The UCX data and control transport of one agent (`RemoteTransfer`): memory registration,
metadata import and the one-sided `write` / `read` between agents, plus the small control
notifications. SSD Pooling policy (which UCX context, which NIC, NUMA locality) lives here; the
generic NIXL machinery is below it, the request protocol above it.

## Layering

* `nixl_rt` – generic async NIXL, including the buffer safety of posted transfers on
  cancellation (`Keepalive` / quarantine: memory stays alive until NIXL is done).
* `transport` (this module) – ssd_pooling policy on top of `nixl_rt`: UCX contexts, NUMA/NIC
  routing, registration, peer metadata import.
* `peer` – control plane (HELLO, PING, request/reply) and the protocol value types
  (`peer::protocol`).
* `task::requester` / `task::serve` – requester and owner logic, including the buffer safety of
  in-flight RPCs (`Delivery`, quarantine of buffers an owner may still write).

Dependency direction: `transport` -> `nixl_rt`, `types`, `telemetry`, `error` only; it imports
neither `peer` nor `task` (enforced by code review).
`peer` -> `transport`, `types`; `task` -> `peer`, `transport`, `types`.

| File | Contents |
|---|---|
| `mod.rs` | `RemoteTransfer` facade (`new`, `new_with_groups` (test-only, `#[doc(hidden)]`), `write`, `read`, `send_control`, control handler, disconnect hook, `local_metadata`, `forget_peer`), `TransferConfig`, `RemoteWrite`, `RemoteRead`, `ControlSend`, `TransferError`, `TransferDirectory`, the single-context (leaf) transfer path |
| `registry.rs` | Registration of memory: leaf, and composite with rollback (`register_composite`, `retire_range`, `cleanup_orphans`, consistency check) |
| `imports.rs` | Import cache of peer metadata (`PeerImport`, `prepare`, `forget_leaf` (leaf half of `RemoteTransfer::forget_peer`, which keeps the composite recursion), composite envelopes of peers) |
| `routing.rs` | Choice of UCX contexts: explicit groups / per-NIC, `UCX_TLS` and device filters, NUMA lookup, byte balancing, progress-thread affinity, building the grouped transport |
| `envelope.rs` | Encoding and decoding of the composite metadata envelope |

`mod.rs` re-exports `is_composite`, `decode_composite_metadata` and `UcxContextGroup` as `#[doc(hidden)]` solely for `tests/ucx_groups.rs`; they are not supported API.

## Transport

A `RemoteTransfer` owns the NIXL agent(s) of one ssd_pooling agent and drives them on the
reactor of an `AgentRuntime`. It is cheap to clone and `!Send`: use it only on the
thread of the runtime that created it.

```rust
let cfg = TransferConfig {
    name: "A".into(),
    incarnation: "1".into(),            // NIXL agent name is "A@1"
    ucx: UcxConfig::default(),
    poll_interval: Duration::ZERO,      // zero: poll every reactor turn
};
let t = RemoteTransfer::new(&rt, &cfg)?;

// Make local DRAM reachable, then publish the metadata to peers.
t.register_memory(buf.as_ptr() as usize, buf.len())?;
let md: TransferMetadata = t.local_metadata()?;   // covers everything registered so far
```

With `cfg.ucx` grouping enabled the transport creates several UCX contexts (one per NIC
or per explicit group) and spreads transfers over them by NUMA node and byte balance;
callers do not see this. `local_metadata` then returns a composite blob and peers
import only the context they need. One NIC (or none) uses a single context.

`write` / `read` move bytes between local memory and memory a peer registered. They
take the peer's current `TransferMetadata` (usually obtained from a `TransferDirectory`
such as the peer pool):

```rust
let ok: bool = t
    .write(
        "B",
        &peer_md,
        &[RemoteWrite { source: local_addr, destination: remote_addr, length: n }],
    )
    .await;
```

* The result is `true` only if every byte arrived. `false` covers a backend mismatch,
  failed metadata import, or a failed transfer; no transfer is in flight when the
  future returns.
* Neighbouring items contiguous on both sides are merged; zero lengths are dropped.
* A transport failure invokes the disconnect hook (`set_on_disconnect`, crate-internal), which the peer
  layer uses to drop the peer. `forget_peer(peer)` discards the imported metadata
  (deferred while transfers still use it).
* NIXL closes the endpoint of an invalidated import forcibly and does not tell the peer: the
  peer's endpoint to us would stay connected to the closed one and drop what it sends. The
  transport therefore sets `NIXL_PLUGIN_UCX_FORCE_CLOSE=0` (graceful close) before it creates
  the first NIXL agent of the process, unless the variable is set.
* `send_control` sends a small notification to a peer and returns `ControlSend::Sent`,
  `Failed` or `Disconnected`; the receiving side installs `set_control_handler`.

Memory rules: addresses given to `register_memory` must stay valid until
`deregister_memory` or drop of the transport; registering the same start address twice,
or an empty range, is `TransferError::Invalid`. Dropping the last clone releases the
registrations and the agents.
