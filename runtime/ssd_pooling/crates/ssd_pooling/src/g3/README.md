# g3 — local disk store

`g3` stores immutable, whole values (byte buffers) on local files or block
devices, keyed by an exact `Key` (namespace + key bytes). Data moves directly
between caller-owned DRAM and the device through NIXL POSIX transfers.

Each load or store posts all active items in one native request. SSD Pooling does not
limit the descriptor count or configure the NIXL descriptor pool size; NIXL's own
resource limits apply. `LocalG3Config::native_kernel_queue` controls the bounded
kernel submission queue.

The main type is `LocalG3`, used through the `LocalStorage` trait (import the
trait to call its methods). Supporting modules:

- `types` — `Key`, `DeviceConfig`, `LocalG3Config`, `Status`, `CloseMode`, ...
- `format` (doc-hidden, test support) — the on-disk record format and device geometry.
- `DeviceIndex` (doc-hidden, test support) — the per-device key index.

## Lifecycle

`new` → `init` → ready → `close`. Devices reserve two metadata regions for
complete compressed snapshots, two authority blocks and a payload area split
into `unit_bytes` extents. Initialization recovers the selected snapshot and
rebuilds the allocator. Corrupt or incompatible media, and media without the
`NIXLG3F2` header, are rejected (a blank block device is formatted on a clean start).

A fenced shared index can restore a clean image after validating the assigned
media and the selected snapshot's encoded checksum. Dirty or unusable mutable
metadata is rebuilt from the selected disk snapshot. Recovered extents remain
protected until the relevant authority is retired. The caller must hold the
exclusive assignment fence, including through close and reader retirement. Every
intervening writer must maintain the same shared region or invalidate and retire
it before disk-only mutation or extent reuse. A clean attach conservatively
requires a subsequent checkpoint even when its contents match disk.

Dirty devices are checkpointed at `LocalG3Config::snapshot_interval` (default
600 seconds). Clean devices write nothing. The per-device transient snapshot
budget defaults to 64 MiB; `snapshot_memory_bytes` must be at least 16 MiB.
Deletion and reclamation may force a checkpoint: removed extents remain
quarantined until readers drain, the replacement is durable, and old authority
is retired. `stats().free_bytes` counts only currently allocatable space.
`close(CloseMode::Clean)` checkpoints remaining changes; `Discard` writes a
reset marker so the next open starts empty. `LocalG3Config::clean_start` does the same at
open: the checkpoint is not read and the device gets a new incarnation, so neither this open
nor a later one recovers the old keys. `LocalG3Config::ephemeral_index` (requires
`clean_start`) never quarantines: a removal releases its extent once readers drained, no
routine or forced checkpoint is written and `checkpoint` fails; only `close(CloseMode::Clean)`
publishes, so after a crash the device opens empty. See the
[disk format](../../../../docs/g3_disk_format.md) and
[contract](../../../../docs/g3_contract.md) for recovery and failure behavior.

## Typical use

```rust
use ssd_pooling::g3::types::{CloseMode, DeviceConfig, InitStatus, Key, LocalG3Config, RegistrationStatus, Status};
use ssd_pooling::g3::{LocalG3, LocalStorage, Transfer};

// On the agent thread that owns `rt: AgentRuntime`:
let g3 = LocalG3::new(rt, LocalG3Config::default());

let status = g3
    .init(vec![DeviceConfig {
        device_id: 1,
        path: "/mnt/nvme0/g3.bin".into(),
        allow_creation: true,
        capacity_bytes: 8 << 30,
        unit_bytes: 1 << 20,
        direct_io: true,
        ..Default::default()
    }])
    .await;
assert_eq!(status, InitStatus::Success);

// Register the DRAM that will be read from / written to.
let reg = g3.register_memory(buf_addr, buf_len as u64);
assert_eq!(reg.status, RegistrationStatus::Success);

// Store, then load, a batch of values.
let items: Vec<Transfer> = (0..n)
    .map(|i| Transfer {
        identity: Key::new("ns", format!("key-{i}")),
        device_id: 1,
        registration: reg.token,
        address: buf_addr + i * size,
        logical_bytes: size as u64,
        ..Default::default()
    })
    .collect();
let stored = g3.store(items.clone()).await;   // BatchResult { status, items }
assert!(stored.items.iter().all(|s| *s == Status::Success));
let loaded = g3.load(items).await;

g3.deregister_memory(reg.token);
let closed = g3.close(CloseMode::Clean).await;
assert!(closed.resources_retired);
```

Other `LocalStorage` calls: `locate(&[Key])` (which devices hold each key),
`list_keys()`, `stats(&[DeviceId])`, `identities(&[DeviceId])`, and
`remove(Vec<Removal>)`.

## Rules for callers

- **Threading.** `LocalG3` is `!Send`; create and use it on the thread that
  owns the `AgentRuntime`. Futures returned by `LocalStorage` are not `Send`.
  `LocalG3Config::execute_threads` selects 0 (I/O on the owner executor) or
  1..=64 native payload workers.
- **Memory.** Registrations never own memory; the caller keeps buffers alive
  and unmoved while a batch uses them. Buffers for `direct_io` devices must be
  4096-aligned. Registered ranges must not overlap.
- **Values are immutable.** Storing a key that is already readable with the
  same length succeeds without I/O; a pending key returns `Busy`. There is no
  eviction: an exhausted device reports `DiskFull`, or `FragmentationFull` when total free units suffice but no contiguous extent fits. Space is freed only by
  `remove`.
- **Batch semantics.** `BatchResult::status` is `InvalidArgument` or `Busy`
  when the whole batch is rejected (then `items` is empty); otherwise `items`
  has one `Status` per input in order. One failed `store` item fails the
  batch: nothing is committed and the others report `Cancelled`. A `load`
  whose items cannot all be resolved submits nothing, and its batch status is
  `Success` only if every item is (else the first failing item's status).
- **Keys.** Namespace and key bytes must be ASCII and within the device's
  `max_key_bytes`; values must be at least `min_object_bytes` and fit the data area.
- **State errors.** Calls made when the store is not ready (for example
  before `init` or during `close`) return `Busy`. `init` is valid only from
  the new state or after a failed init.
- **Close.** `close` stops admission, waits for running operations, persists,
  and retires native resources. Retryable persistence failures retain their
  state for direct G3 callers. The Agent retires the store even if persistence
  fails during shutdown. Concurrent `close`/`init` returns `Busy`; a completed
  close returns its cached result. `CloseResult::resources_retired` indicates
  when the store can be safely dropped.
