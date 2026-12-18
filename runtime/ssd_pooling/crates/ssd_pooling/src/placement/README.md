# placement

Pure, I/O-free helpers that decide *where* objects live and keep the bookkeeping needed for
that decision. The task layer (`task::*`) and the agent compose them; none of them touch the
network or the disks.

| Submodule | Purpose |
|---|---|
| `keys` | Conversions between API identities (`ObjectIdentity`) and G3 keys / reclaimer ids |
| `node_selector` | Which node (this one or a peer) receives a store |
| `store_placement` | NUMA-aware round-robin order of local disks for a store |
| `store_reclaimer` | Per-device approximate LRU (generational clock scan) used to pick eviction victims; see [`docs/reclaimer.md`](../../../../docs/reclaimer.md) |
| `owner_window` | Per-owner FIFO limit on outstanding remote requests |
| `location_hints`, `key_span` | Crate-internal helpers (hint rules, span attributes) |

## Threading

Everything here is single-threaded: state lives in `Cell` / `RefCell` / `Rc` and is meant to be
used from the agent thread only. Share a `StoreReclaimer` as `Rc<RefCell<Box<dyn StoreReclaimer>>>`.

## Choosing the store target

A `NodeSelector` answers "who owns this store?": `None` means store locally, `Some(name)` means
send it to that peer. The first location hint wins unless it names this node; without hints the
policy decides.

```rust
use ssd_pooling::placement::node_selector::{LocalNodeSelector, NodeSelector};

let selector = LocalNodeSelector::new("me");           // always local unless hinted
assert_eq!(selector.select(&[]), None);
assert_eq!(selector.select(&["peer-b".to_string()]), Some("peer-b".to_string()));
```

Inside the crate, `make_node_selector(policy, me, peers, random_seed())` builds the selector for a
`PlacementPolicy`: `AlwaysLocal` gives the local selector, `Auto` and `Rr` give a round robin over
the sorted connected peers plus this node. Peers come from an implementation of `ConnectedPeers`.

## Ordering local disks

`StorePlacement` owns the list of `StoreDisk`s and hands out candidate device ids in
round-robin order. Disks on the requested NUMA node come first, the rest follow, and each
node has its own rotation counter. A hint without a matching disk (or no hint) uses one shared
rotation over all disks.

```rust
use ssd_pooling::placement::store_placement::{StoreDisk, StorePlacement};

let mut placement = StorePlacement::new(vec![
    StoreDisk { device_id: 1, unit_bytes: 4096, min_object_bytes: 1, data_bytes: 1 << 40, max_key_bytes: 256, numa_node: Some(0) },
    StoreDisk { device_id: 2, unit_bytes: 4096, min_object_bytes: 1, data_bytes: 1 << 40, max_key_bytes: 256, numa_node: Some(1) },
]);
let order = placement.candidates(Some(0));   // [1, 2]; the next call rotates within node 0
let disk = placement.find(order[0]);         // Option<&StoreDisk>
```

`candidates` takes `&mut self` because it advances the rotation.

## Tracking recency for eviction

`make_store_reclaimer(policy)` returns a `Box<dyn StoreReclaimer>` for an `EvictionPolicy`
(`None` tracks nothing and `enabled()` is false; `Lru` keeps a per-device order). Keys are
identified by their reclaimer id (`keys::order_id`).

```rust
use ssd_pooling::placement::keys::g3_key;
use ssd_pooling::placement::keys::order_id;
use ssd_pooling::placement::store_reclaimer::{make_store_reclaimer, KeyLocation};

let mut order = make_store_reclaimer(EvictionPolicy::Lru);
let id = order_id(&g3_key(&identity));
order.touch(device_id, &id);                  // most recently used
let victims = order.victims(device_id, 8, &HashSet::new());  // oldest first
order.forget(device_id, &id);

// Keys recovered at startup go to the front (evicted first), in the given order.
order.seed(&[KeyLocation { identity: id, device_id }]);
```

`victims` skips the identities in its `skip` set and never mutates the order.

## Limiting requests per owner

`OwnerWindows::new(limit)` allows `limit` outstanding permits per owner (0 behaves as 1). Further
`acquire` calls queue FIFO; a released permit passes directly to the oldest waiter, so nobody can
overtake it. Dropping a `Permit` releases it; dropping the `acquire` future cancels the wait.

```rust
let windows = OwnerWindows::new(4);
let permit = windows.acquire("peer-b").await?;   // Err(WindowClosed) after close()
// ... send the request ...
drop(permit);

windows.close();   // aborts all waiters; permits already held stay valid
```

The handle is cheap to clone and all clones share the same windows.
