# directory

The peer directory contract: the interface that membership watchers
(the etcd and TCPStore clients) drive when peers join, change endpoint, or
leave. The module contains the `PeerDirectory` trait with its error type
`PeerDirectoryError`, and the `RemoteKeyLookup` trait that resolves which
owners hold keys. Implementations live elsewhere (the agent core implements
`PeerDirectory`; the etcd client, the TCPStore client and the agent's callback
lookup implement `RemoteKeyLookup`; tests provide their own).

## Implementing a directory

```rust
use std::cell::RefCell;
use std::collections::HashMap;
use ssd_pooling::directory::{PeerDirectory, PeerDirectoryError};
use ssd_pooling::types::PeerEndpoint;

#[derive(Default)]
struct Peers(RefCell<HashMap<String, PeerEndpoint>>);

impl PeerDirectory for Peers {
    fn add_peer(&self, owner: &str, ep: PeerEndpoint) -> Result<(), PeerDirectoryError> {
        let mut m = self.0.borrow_mut();
        if m.contains_key(owner) {
            return Err(PeerDirectoryError::AlreadyExists(owner.to_string()));
        }
        m.insert(owner.to_string(), ep);
        Ok(())
    }

    fn update_peer(&self, owner: &str, ep: PeerEndpoint) -> Result<(), PeerDirectoryError> {
        match self.0.borrow_mut().get_mut(owner) {
            Some(slot) => { *slot = ep; Ok(()) }
            None => Err(PeerDirectoryError::Invalid(format!("unknown peer {owner}"))),
        }
    }

    fn remove_peer(&self, owner: &str) {
        self.0.borrow_mut().remove(owner);
    }
}
```

## Driving a directory

A membership watcher translates discovery events into trait calls:

```rust
fn on_join(dir: &dyn PeerDirectory, owner: &str, ep: PeerEndpoint) {
    match dir.add_peer(owner, ep) {
        Ok(()) => {}
        Err(PeerDirectoryError::AlreadyExists(_)) => { /* already known */ }
        Err(e) => eprintln!("rejected {owner}: {e}"),
    }
}
```

## Contract

- `add_peer` fails with `PeerDirectoryError::AlreadyExists` if the owner is
  already present; it does not overwrite.
- `update_peer` replaces the endpoint of an owner; an invalid or unknown peer
  yields `PeerDirectoryError::Invalid`.
- `remove_peer` is infallible; removing an unknown owner is harmless.
- All methods take `&self`, so implementations use interior mutability. The
  watchers run on the agent's single-threaded tokio executor and the
  directory is shared as `Rc<dyn PeerDirectory>`, so the methods are only ever
  called on that one thread: implementations need not be `Send` or `Sync`, and
  `RefCell`/`Cell` is enough.
- Owner names are plain `&str` identifiers; `PeerEndpoint` is defined in
  `crate::types`.

## Remote key lookup

`RemoteKeyLookup` finds the owners of keys that are not held locally.

A provider implements these methods:

- `find_remote(ids)` takes a list of `(namespace, key)` identities and returns
  a `LocalBoxFuture` that resolves to `LocationHints`: the owner names per
  identity. Unknown keys are absent from the result.
- `find_remote_fresh(ids)` is the same, but the answer must not be older than the last
  announcement that completed before the call; it is used where a missed owner is not
  tolerable (`batch_delete`). It defaults to `find_remote`, for providers whose reads are
  never stale (TCPStore, the callback); the etcd client overrides it.
- `provider()` returns the provider name used in traces: `"etcd"`,
  `"tcpstore"` or `"callback"`.

```rust
use ssd_pooling::directory::RemoteKeyLookup;

let hints = lookup.find_remote(vec![("ns".into(), b"key".to_vec())]).await?;
let provider = lookup.provider();
```

The load, exists and delete tasks in `task` hold an optional `Rc<dyn RemoteKeyLookup>`.
When keys are not found locally, a task calls `find_remote` (delete: `find_remote_fresh`)
with the missing identities and uses the returned hints to choose the owners to ask; it
records `provider()` in its trace. Without a lookup, only the local disks and the peers
named in the objects' location hints are used. The futures are not `Send`; they run on the
agent thread.
