# `task`

The operation layer of an agent. It turns a batch request (exists / load / store) into work
on the local disks and on remote peers:

- **Delete**: `DeleteTask` finds the owners (location hints, else the key lookup plus this agent),
  deletes on this agent's disks through `LocalDeleter` and sends `DELETE_BATCH` to the other
  owners; `LocalDeleter` is also the owner side of that RPC (see `docs/delete.md`).
- **Local side**: `ExistsTask`, `LoadTask`, `StoreTask`, `LocalStorer`, `exists_local`, on top
  of `TrackedLocalG3` and `DiskReclaimer` (see `tracked_g3/README.md`). `ExistsTask`,
  `DeleteTask` and the `TaskFactory` are crate-private. `ExistsTask` checks the local disks, then
  asks the key lookup (if configured) or else the hinted peers.
- **Requester side of remote traffic** (`task/requester/`: `loader.rs`, `storer.rs`,
  `api.rs`): `RemoteLoader` and `RemoteStorer` fetch / push values
  from / to other agents over the peer RPC channel and the UCX transfer layer. The local tasks
  only see them through `task::requester::api`, which holds the `RemoteLoad` / `RemoteStore`
  traits and all item, result and `RemoteStatus` types; the engines implement the traits.
- **Owner side** (`task::serve`): `RemoteLoadServer` and `RemoteStoreServer` answer such
  requests from peers and count the served volume; the agent exposes them on the peer control
  channel through the factory.

Inside the crate the agent builds one `TaskFactory` (`factory.rs`) from a `TaskFactoryConfig`
and the transfer machinery (`RemoteDeps`): it owns the local disks, the requester engines and
the owner servers, and implements `PeerRequestHandler`. The requester engines and owner
servers below are the types that callers outside the factory (tests, tools) construct
directly; every public `*Config` has a `Default`.

## Threading

Everything here is `Rc`-based and runs on the single agent thread (a `tokio` `LocalSet`).
Tasks and servers are not `Send`. `RemoteLoader`, `RemoteStorer`, `RemoteLoadServer` and
`RemoteStoreServer` are cheap to clone (shared state behind an `Rc`).

## Local load / store

A task is built for one batch and consumed by `exec`. Results are positional: one
`PresenceResult` per input item, in order.

```rust
use ssd_pooling::task::load::{LoadItem, LoadTask};
use ssd_pooling::task::requester::api::NoRemoteLoad;

let items = vec![LoadItem { object, registration }]; // object.buffer must be set
let outcome = LoadTask::new(Some(tracked.clone()), "me", None, Rc::new(NoRemoteLoad), items)
    .exec()
    .await;
for r in &outcome.results {
    // r.status: QueryStatus::Success / NotFound / Error, r.owner: who served it.
    // An item without a buffer is an Error; nothing is read or fetched for it.
}
if outcome.unsettled {
    // A peer may still write a caller buffer: keep the batch's buffers reserved.
}
```

Stores go through a `LocalStorer` (disk placement, eviction, key announcement); `StoreTask`
adds node selection and remote fallback:

```rust
use ssd_pooling::task::local_storer::{StoreItem, LocalStorer};
use ssd_pooling::task::store::StoreTask;

// `tracked` and `reclaimer` are built as described in `tracked_g3/README.md`.
let storer = Rc::new(LocalStorer::new(Some(tracked), "me", placement, reclaimer, observer));

let results = storer.store(vec![StoreItem { object, registration, ..Default::default() }]).await;
// or, with node selection and a remote store:
let results = StoreTask::new(storer, selector, Rc::new(NoRemoteStore), items).exec().await;
```

`exists_local(Some(&tracked), &identities)` returns a `QueryStatus` per identity from the local
disks only (`Success` if located, else `NotFound`; a prediction, since no lease is taken).
Without storage or disks, stores fail.

## Remote loads and stores (requester)

`RemoteLoader::load` takes `RemoteLoadItem`s (identity, destination `address`, `length`,
ordered `candidates`) and returns one `RemoteLoadResult` per item. Candidates are tried in
order; `RemoteStatus` is `Success`, `NotFound` (every source confirmed absence), `Error`,
`Quarantined`, `FragmentationFull` or `CapacityFull`. Loads produce `Success`, `NotFound`,
`Error` and `Quarantined`; stores produce `Success`, `Error`, `FragmentationFull` and
`CapacityFull`.

```rust
use ssd_pooling::task::requester::api::{RemoteLoadItem, RemoteStatus};
use ssd_pooling::task::requester::loader::{RemoteLoader, RemoteLoaderConfig};

let loader = RemoteLoader::new(
    RemoteLoaderConfig { self_name, requests_inflight, direct_receive,
                         load_timeout, stages },
    rpc, staging_pool, windows,
);
// or RemoteLoaderConfig { self_name, ..Default::default() }
let results = loader.load(items, &trace).await;
```

`RemoteStorer::new(RemoteStorerConfig { .. }, rpc)` and `store(items, &trace)` mirror this
with `RemoteStoreItem` / `RemoteStoreResult`.

Rules a caller must follow:

- Caller buffers (`address`/`length`) must stay valid and untouched until the future
  completes. With `direct_receive`, a `Quarantined` item means the owner may still write the
  buffer: do not reuse it.
- `RemoteStorer::store` may return an `Error` item only after the request deadline has
  passed, because the owner can read the source buffer until then.
- A failed or timed-out request is reported per item as `Error`; the futures themselves do
  not fail.
- Implement `RemoteLoad` / `RemoteStore` to substitute the transport; `NoRemoteLoad` /
  `NoRemoteStore` report every item as `Error`.

## Owner side: `task::serve`

`RemoteLoadServer::new(g3, staging, transfer, directory, RemoteLoadServerConfig { .. }, touch)`
reads located values from the local G3 into a staging slot and writes them to the requester;
`RemoteStoreServer::new(staging, transfer, directory, sink, RemoteStoreServerConfig { .. })`
pulls values from the requester into staging and hands them to a `LocalStoreSink` (defined in
`serve/sink.rs`, together with `StagedStoreBatch`; `LocalStorer` implements it):

```rust
use ssd_pooling::task::serve::sink::{LocalStoreSink, StagedStoreBatch};

impl LocalStoreSink for MySink {
    fn store_from_staging(&self, batch: StagedStoreBatch)
        -> LocalBoxFuture<'_, Vec<PeerStatus>> {
        // Place batch.items (addresses in the staging pool) on disk; return one status per
        // item, in order: `Success`, `StagingNoSpace` or `IoError`. The memory stays valid until the
        // future completes.
    }
}
```

`serve(request)` on either server returns the reply for a validated peer request; its
`PeerStatus` is the overall outcome and `results` the per-object statuses. The owner budget
of a request is `min(request.timeout, configured timeout / 3)`.

Agents expose the servers on the peer control channel through the factory, which implements
`PeerRequestHandler`; tests can wrap the servers in their own `PeerRequestHandler` and pass it
to `PeerRequestDispatcher::new`.

## Configuration objects

| Type | Configures |
|------|------------|
| `RemoteLoaderConfig` | `RemoteLoader` (`self_name`, requests in flight, direct receive, load timeout, `stages` metrics) |
| `RemoteStorerConfig` | `RemoteStorer` (`self_name`, staging slot size, store timeout; no `stages`: stores have no pipeline stages to time) |
| `RemoteLoadServerConfig` | `RemoteLoadServer` (load timeout, pipeline group size, staging registration, `stages` and agent metrics) |
| `RemoteStoreServerConfig` | `RemoteStoreServer` (store timeout, staging registration, NUMA node, agent metrics) |

The wire limit of objects per request (`MAX_WIRE_BATCH_OBJECTS`) is a protocol constant, not a
configuration field.
