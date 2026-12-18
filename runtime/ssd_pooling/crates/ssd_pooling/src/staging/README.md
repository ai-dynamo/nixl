# staging

Fixed-size memory slots used as bounce buffers between SSD I/O and
network transfers. The pool is one anonymous mapping of `slots * slot_bytes`, 2 MiB
aligned and advised `MADV_HUGEPAGE` (O_DIRECT reads into huge pages pin far fewer
pages). A slot is leased through `StagingPool::acquire` and returned automatically
when the `Slot` lease is dropped.

The module is `staging::pool`. The crate's agent creates one `StagingPool` from the
`AgentConfig` fields `staging_slots`, `staging_slot_bytes` and
`staging_device_numa_nodes`; the load/store tasks lease slots from it. The
only members reachable from outside the crate are `StagingPool` (for inspecting a pool;
tests build one with the hidden `StagingPool::build`) and `StagingError`.

## Geometry

* `slots` is in `1..=4096`.
* `slot_bytes` is a positive multiple of 4096 (the direct-I/O block size).
  `padded(len)` rounds an object length up to that block size.
* With a non-empty device -> NUMA node map, each slot is split into one slab per
  distinct node (sorted by node id). The slab size (`slot_bytes / nodes`) must be a
  multiple of 2 MiB, and each slab is bound to its node with `mbind`. A disk's slab
  is `StagingNumaLayout::device_slabs[device]`. An empty map disables slabs.
* `mbind` failures are best effort: a warning is logged and the pool keeps working.

Invalid geometry yields `StagingError::InvalidGeometry`, a failed mapping
`StagingError::Map`.

## Leasing a slot

`StagingPool` is constructed by the agent core (`StagingPool::new`, crate-internal); the snippet shows how crate code uses it. The public constructor visible to tests is the hidden `build`.

```rust
use ssd_pooling::staging::pool::StagingPool;
use ssd_pooling::telemetry::StagingUse;
use std::collections::BTreeMap;
use tokio::time::Instant;
use std::time::Duration;

let pool = StagingPool::new(8, 32 << 20, &BTreeMap::new())?;
let deadline = Some(Instant::now() + Duration::from_secs(5));

// Wait (FIFO) until a slot is free or the deadline passes.
let mut slot = pool.acquire(StagingUse::Serve, deadline).await?; // Err(StagingError::Timeout)
let buf: *mut u8 = slot.data();   // start of the slot, `slot_bytes` long
// ... read from SSD into `buf`, then send from it ...
slot.release();                    // or just drop `slot`
```

`StagingUse` says which side wants the slot:

* `Serve` – owner side: SSD reads, then network writes from the slot.
* `Receive` – requester side: network writes into the slot, then a copy into caller
  buffers. Receive leases are capped at `slots - 1` (minimum 1) so that serving can
  always make progress.

Waiters are served in FIFO order. A waiter that may not take a free slot (a Receive
over its cap) does not block eligible waiters behind it. A future dropped while
waiting leaves the queue cleanly and returns an already granted slot to the pool; a
grant that races with the deadline wins over the timeout.

## Transfers outliving the lease

A slot that is handed to an asynchronous transfer must not be reused while the
transfer may still touch it:

```rust
let ka = slot.keepalive();   // nixl_rt::Keepalive holding a pin on the slot
// pass `ka` along with the transfer request; keep it until the transfer ends
slot.release();              // deferred while any pin is alive
```

Releasing or dropping the `Slot` while pins exist defers the slot's return until the
last pin is dropped. `Slot::quarantine()` takes the slot out of use for a hold (the time UCX needs to
complete or fail a posted transfer plus a margin; `NIXL_SSD_POOLING_STAGING_QUARANTINE_SECS`
overrides it), after which it returns to the pool; it is counted as quarantined meanwhile.
Use it when a transfer failed and the NIC may still be accessing the memory. A pin obtained with
`Slot::pin()` can quarantine the slot even after the lease is gone.

## Observability

`StagingPool::attach_gauges(Arc<StagingGauges>)` mirrors free / quarantined /
receiving / per-use waiter counts into atomics that any thread can read.
`attach_metrics(SsdPoolingMetrics)` records acquire wait time, exhaustion events and
time spent with no free slot.

## Threading

The pool and its slots are single-threaded: they hold `Rc`/`RefCell` and live on the
agent thread. Only `StagingGauges` is shared across threads. The mapping is
unmapped when the last handle to the pool (including outstanding slots and pins)
is dropped.
