# Local G3 contract

G3 (`LocalG3`, `crates/ssd_pooling/src/g3`, see its [README](../crates/ssd_pooling/src/g3/README.md)) is
a storage component driven by the single Agent thread. It
stores whole values on a fixed set of regular files or block devices through NIXL POSIX AIO.
The caller selects devices and owns placement, eviction, task admission,
buffer overlap checks, file exclusivity, and caller-memory lifetime.

## API and lifetime

- `init()` asynchronously validates both authorities and the selected snapshot,
  rebuilds the index and extent allocator, and retires any older authority before
  accepting work. Media without the `NIXLG3F2` header is rejected. Blocking
  stat/open/fallocate runs on a filesystem worker; NIXL reads/writes await the
  `NixlAsyncAgent` of the [reactor](../crates/ssd_pooling/src/nixl_rt/README.md).
- `register_memory()` and `deregister_memory()` are synchronous calls on the Agent thread.
  Registration IDs are never reused, so stale tokens are rejected.
  NIXL rejects deregistration while a transfer still uses the registration.
- `locate(span)` and `stats(span)` inspect memory only. Availability may change
  before a later load.
- `store()` reserves index entries and extents, awaits payload transfer, then
  commits or rolls back. Same-key pending stores return BUSY. A readable value
  of the same length succeeds without comparing or rewriting its payload.
- `load()` holds read leases through native completion. `remove()` hides entries,
  waits for readers, and quarantines their extents until a snapshot excluding
  them is durable and older authority is retired. A failed persistence leaves
  extents quarantined; free space reports only currently allocatable units.
- Batch structural errors start no work. Otherwise ordered per-item results
  report missing keys/devices, invalid sizes, disk exhaustion, or native errors.
  One failed item fails the whole batch: no I/O starts after a preparation
  failure. A failed native request fails all active items (IO_ERROR). Stores
  publish nothing, so their otherwise-successful items report CANCELLED. The
  batch status of a load is SUCCESS only if every item is: otherwise it is the
  status of the first failing item (CANCELLED only if none failed otherwise).

Store sources stay immutable and load destinations exclusive through operation
completion. Buffers must fit their registered regions; G3 validates tokens and
address arithmetic but does not enforce containment or task-level conflicts.
G3 has no staging: each value is one native descriptor directly from or into the
caller buffer. NIXL releases ownership of those buffers on a terminal status
(success or error). Buffered devices transfer exactly `logical_bytes` at any address.
Direct I/O (O_DIRECT) devices transfer `logical_bytes` rounded up to 4096 bytes
and reject items whose address is not 4096-byte aligned (INVALID_ARGUMENT);
callers (the Agent task layer) guarantee that the padded buffer lies within the
registration. Load overwrites that padding and store writes it to media. Each
batch submits all active items in one native request; SSD Pooling adds no descriptor-count
limit or chunking. The `LocalG3Config::backend` (AIO or io_uring) chooses the NIXL POSIX
kernel interface. SSD Pooling uses NIXL's default descriptor pool and configures only the
bounded kernel submission queue (`native_kernel_queue`). The NIXL implementation is
unmodified. NIXL's POSIX plugin has a shared 65,536-entry POSIX descriptor pool per
backend instance. Exceeding its available capacity is unsupported: upstream can
leave a partially queued request after returning an error, making subsequent I/O
unsafe. Callers must keep aggregate native I/O within backend capacity. Concurrency limits belong
to the task layer.

## Completion and shutdown

All native transfers use `NixlAsyncAgent`. The reactor polls them on the owning
thread; there is no separate G3 completion thread or handoff queue (with
`execute_threads` > 0 the payload workers are separate POSIX agent threads). Cancellation
does not release buffers or extents until submitted native I/O and request release
finish. A cancelled store rolls back. Failed
request releases are retried.

Lifecycle is NEW → INITIALIZING → READY → CLOSING → CLOSED; a failed initialization ends in FAILED and
may be retried when native ownership is settled. Dirty devices are checkpointed
at a configurable interval (default 600 seconds); unchanged devices write no
snapshot. Delete and reclamation batches can force an earlier checkpoint, and
ordinary stores do not wait for routine snapshot I/O. Reclamation uses its own
projected capacity while public free space excludes quarantined extents.
With `LocalG3Config::ephemeral_index` (valid only with `clean_start`) there are
no routine or forced checkpoints and no quarantine: a removal releases its
extent after its readers drain, `checkpoint` fails, and only CLEAN close
publishes a snapshot. A crash therefore recovers the empty snapshot that
initialization wrote.

Close fences admission, stops timers, waits for operations and removal scopes,
and joins publication before retiring native resources. CLEAN publishes any
remaining dirty mappings; unchanged devices need not write. DISCARD durably
writes a reset marker so the next initialization produces an empty incarnation.
A failed checkpoint retains extent quarantine. A NIXL transfer error completes
native I/O and releases its buffers. A failed authority write is retried with the
same contents before any newer authority can be published.

See [the on-disk format](g3_disk_format.md) for reconstruction, the authority
retirement sequence and crash behavior. The durability protocol assumes that
a successful `fdatasync` after the writes honors its persistence
boundary and that the caller has exclusive file ownership.

## Device open flags and durability

A device file is opened `O_RDWR | O_CLOEXEC`, plus `O_DIRECT` when `direct_io` is set and
`O_EXCL` for a block device. It is never opened with `O_SYNC`: a completed write is not
durable by itself. The snapshot protocol only relies on durability at the following
points, and each is covered by an explicit `fdatasync` of the device file on the blocking
pool before the step counts as done:

* payload of the captured view, before the snapshot body is written (one barrier per
  publication, taken after the view is captured);
* every snapshot body chunk and snapshot header;
* every authority write (commit and retirement), so extents are released only after a
  durable retirement;
* the reset header, the initial empty snapshot, authorities and the active header
  written when a device is initialized.

A failed `fdatasync` is an uncertain write: it is handled like a failed transfer
(retry of the same authority, no release of quarantine). Payload written after the last
committed snapshot is not covered by the protocol, so a crash loses it; recovery does
not use per-store durability. Batching the barriers (one per publication for payload)
keeps the store path free of per-write syncs.
The device file creation path (`allow_creation`) always syncs the preallocated file.

## Device types

A device is a regular file or a block device; anything else (directory, character device,
...) is `InvalidArgument`. Regular files are unchanged: the size must equal `capacity_bytes`,
and a missing path is created and preallocated when `allow_creation` is set.

A block device:

* **Capacity** comes from `BLKGETSIZE64`. `capacity_bytes` must be **at most** the device
  size (it does not have to be equal): the store uses the first `capacity_bytes` bytes and never
  touches the rest. A larger value is `InvalidArgument`. Nothing is preallocated or truncated.
* **`allow_creation` is invalid** (`InvalidArgument`): a block device is never created or sized
  by the store.
* **Opened with `O_EXCL`**, so the open fails (`EBUSY`, reported as `IoError`) while the device
  is mounted or held by another exclusive opener, and two devices of one init naming the same
  device (`st_rdev`) are rejected.
* **Alignment**: the logical block size (`BLKSSZGET`) must be a power of two of at most 4096,
  so that every offset the store uses (multiples of 4096) is aligned for `O_DIRECT`. With
  `direct_io`, `capacity_bytes` must also be a multiple of it.
* **Initialization**: a device that holds an NSP header is opened like a file (recovery from
  its checkpoint, or reset with `clean_start`). A device that does not is never formatted
  implicitly. It is formatted only if `clean_start` is set **and** its first 4096 bytes are all
  zero, i.e. it was blanked (`blkdiscard`, `dd if=/dev/zero ... count=1`, or a new loop device).
  Otherwise the open fails with `InvalidArgument` and nothing is written: a device with a
  filesystem or partition table has non-zero bytes there (GPT, MBR, ext4 and XFS superblocks
  all lie in that range), and `clean_start` means "discard NSP's data", not "overwrite
  anything". Only the first 4096 bytes are inspected; zero them to reuse a device that
  holds other data. Without `clean_start` a blank device is `InvalidArgument` too, so the first
  start of a new device uses `clean_start`.
* The NIXL POSIX backend reads and writes the device through the file descriptor like a file;
  `tests/block_device.rs` exercises it on a loop device (`direct_io`
  on/off, restart with recovery and with `clean_start`).

## Build

G3 builds against the NIXL of this checkout (`nixl-sys`, `src/bindings/rust`). See the
[developer guide](../DEVELOPING.md#building-nixl-ssd-pooling) for commands. The G3 tests are
`crates/ssd_pooling/tests/g3_io.rs` (I/O over NIXL POSIX files, under `SSD_POOLING_TEST_DIR`, see
[testing.md](testing.md#environment-variables-of-the-tests)) and the unit tests of
`crates/ssd_pooling/src/g3`.
