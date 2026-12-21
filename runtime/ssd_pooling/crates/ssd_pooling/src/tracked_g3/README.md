# `tracked_g3`

Access to the local store with approximate-LRU tracking (clock scan, see
[`docs/reclaimer.md`](../../../../docs/reclaimer.md)) and the eviction that frees disk
space. The module depends on `g3`, `placement`, `events`, `telemetry` and `types`, not on `task`.

- `store.rs`: `TrackedLocalG3`, a cheap-to-clone decorator of `LocalG3`. Keys that were
  loaded or stored successfully are touched in a shared recency tracker (`SharedOrder`);
  removed keys are forgotten. Everything else is forwarded to `LocalG3`.
- `key_locks.rs`: per-key locks, held by every task that changes a key on the disks until its
  announcement finished (`TrackedLocalG3::lock_keys` / `try_lock_keys`); see `docs/delete.md`.
- `reclaimer.rs`: the `DiskReclaimer` trait (`reclaim`, `reclaim_batch`, `kick`, `close`),
  the `ReclaimStatus` result and `make_disk_reclaimer`, which builds the LRU implementation
  over a `TrackedLocalG3`.

## Building the pieces

```rust
use ssd_pooling::placement::store_reclaimer::make_store_reclaimer;
use ssd_pooling::tracked_g3::{make_disk_reclaimer, SharedOrder, TrackedLocalG3};

let order: SharedOrder = Rc::new(RefCell::new(make_store_reclaimer(policy)));
let tracked = TrackedLocalG3::new(g3.clone(), order);
let reclaimer = make_disk_reclaimer(Some(tracked.clone()), disk_ids, eviction, observer.clone());
```

`make_disk_reclaimer` returns an `Rc<dyn DiskReclaimer>`. Without storage, without disks or with an
eviction policy that is not LRU, it returns a reclaimer that never evicts and answers every
`reclaim` with `NotPossible`.

## Reclaim flow

A storer that cannot place a value calls `reclaim`:

```rust
let status = reclaimer.reclaim(device_id, bytes, protected_keys).await;
if status == ReclaimStatus::Reclaimed {
    // At least `bytes` are free on `device_id`.
}
```

`reclaim` evicts least recently used keys of the device, never those in `protected_keys`,
until the requested contiguous allocation fits and the low watermark is reached.
For a store batch, `reclaim_batch` uses separate targets for total free space and
the largest individual contiguous extent. The total target is capped at usable
disk capacity. Removed keys are announced as `REMOVED` through the `KeyChangeObserver`. A victim is locked until its announcement
finished; keys that are locked (a store or delete is changing them) are skipped. After successful stores the caller invokes `kick()`, which
starts background eviction for every disk above its high watermark. `close()` stops
evicting.

Eviction uses one G3 reclamation scope across all victim chunks. Its private
projected capacity includes only that operation's reader-drained quarantine;
public free space remains allocatable space. Victim selection also checks
projected contiguous allocation to avoid treating fragmented free units as room
for one object. The scope finalizes once, even after partial progress or a stop,
and reports success only after persistence releases enough actual contiguous
space. Failed finalization leaves hidden records quarantined and returns
`NotPossible`. Cancellation ownership and deferred finalization belong to G3's
reclamation guard.
