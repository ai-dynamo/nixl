# Stores

`batch_store` writes whole values from registered caller memory to disks (it needs at
least one configured disk). The caller chooses the destination with the object's
**first location hint**. Objects without hints follow the Agent's
`placement_policy` (see [remote stores](remote_store.md#placement-policy)):

| First hint | Destination |
|---|---|
| none | by `placement_policy`: this Agent's disks (`ALWAYS_LOCAL`, default), or this Agent or a connected peer in turn (`RR`, `AUTO`) |
| this Agent's name | this Agent's disks |
| another Agent | that Agent's disks, see [remote stores](remote_store.md) |

A hint overrides the policy; later hints are ignored for stores. There is no
fallback: a remote object whose owner is unknown, unconnected or failing is `ERROR`,
without trying other hints or local disks. A batch may mix local and remote
objects; `StoreTask` splits it by first hint, runs both parts concurrently and
merges the results in input order. The sections below describe the local part.
With an ETCD metadata provider a stored key is announced to ETCD before the
object is `SUCCESS` (see [remote keys](remote_keys.md)), so other Agents find and
load it. The Agent that stores a key announces it and calls its key-change callback
(see [key changes](key_changes.md)): this Agent for local stores, the owner for remote
ones. After eligible-disk fallback and configured [eviction](#eviction), an
object that still cannot be stored reports `FRAGMENTATION_FULL` when any
healthy eligible disk has enough allocatable free units for its length rounded
up to that disk's unit size but no sufficiently large contiguous extent. It
reports `CAPACITY_FULL` when every eligible disk lacks sufficient total units,
and `ERROR` for hard failures. Free space cannot be combined across disks;
reserved, pinned and checkpoint-protected extents are not allocatable. Objects that
fail have no owner. The batch and poll status is `ERROR` if any object fails.

| Layer | Component |
|---|---|
| Admission | `SsdPoolingAgent::batch_store` (validation, buffer reservations, handle) |
| Task | `TaskFactory::store` → `StoreTask` (routes by first hint) |
| Storers | `LocalStorer` (local disks, owns `StorePlacement`, one per Agent, owned by `TaskFactory`), `RemoteStorer` (other Agents) |
| Eviction | `DiskReclaimer` (`NoDiskReclaimer` or `LruDiskReclaimer` with a `StoreReclaimer` order; `TaskFactory`), see [Eviction](#eviction) |
| Storage | `LocalStorage::store` (`LocalG3`) |

Stored values are immediately readable by local loads, by other Agents'
[remote loads](remote_load.md) and by local and peer `batch_exists`.

## Disks

Rust passes `AgentConfig::disks` (`DiskConfig`: a G3 `DeviceConfig` and an
optional NUMA node). Python passes `disks`, a list of `DiskConfig` dictionaries
that the bindings convert:

| `DiskConfig` key | Native field | Default |
|---|---|---|
| `path` (required) | `DeviceConfig::path` | — |
| `create` | `allow_creation` | `False` |
| `capacity_bytes` | `capacity_bytes` | `0` |
| `unit_bytes` | `unit_bytes` | `65536` |
| `min_object_bytes` | `min_object_bytes` (0 means 1) | `1` |
| `key_bytes` | `max_key_bytes` | `256` |
| `numa_node` | `DiskConfig::numa_node` | none |

`path` is a regular file or a block device ([device types](g3_contract.md#device-types)).
Other keys raise `ValueError`. Disks are opened without `O_SYNC`; the snapshot protocol
issues `fdatasync` barriers where it needs durability
([durability](g3_contract.md#device-open-flags-and-durability)). The Agent-wide `direct_io` sets `direct_io` on
every disk. The Agent-wide `io_backend` (`AgentConfig::disk_io`, `"aio"` or `"uring"`)
selects Linux AIO (default) or io_uring for disk I/O in the NIXL POSIX backend;
`"uring"` fails disk initialization where io_uring is unavailable. The Agent-wide
`disk_poll_interval_us` (`AgentConfig::disk_poll_interval`, 0–1000000, default 0) is the
interval at which in-flight disk transfers are polled; each is checked once right after it
is posted, and 0 re-polls on every event-loop turn while a transfer is in flight (busy, but
only then). The default is 0 because the Agent thread spins while work is outstanding anyway
(see `peerconnection.md`, Threads and shutdown), so a timer poll could only add its interval to the completion latency. Python disks take device IDs 1..N in list order; ETCD disk IDs are
allocated separately per disk UUID.

## Clean start

By default an Agent recovers the keys of the last checkpoint of every disk at startup. With
`clean_start=True` (Python config key; Rust `AgentConfig::clean_start`; default `false`) it
starts with empty local disks instead:

```python
agent = Agent({"name": "n0", "clean_start": True,
               "disks": [{"path": "/mnt/nvme0/pool.bin", "create": True, "capacity_bytes": 1 << 40}]})
```

- Applies to every disk of the Agent, at construction only; remove the option for the next
  restart (it is not remembered). Every restart with `clean_start` clears again.
- A recognized disk file keeps its geometry but gets a new incarnation (UUID); its checkpoint
  is not read and nothing is replayed. The RESET marker with the new incarnation is written
  durably before anything else, so a crash during startup, or a later restart without
  `clean_start`, never revives the old keys: the old authority blocks and checkpoint belong to
  another incarnation. The payload area is not overwritten (no secure erase).
- The disk file must still pass the usual checks (valid header, same geometry and limits as the
  configuration); a corrupt or mismatching file is rejected, not reformatted, and a missing file
  needs `create`. Files that are not configured disks, and other Agents' disks and keys, are
  not touched.
- Metadata that is not local stays as it is: key lookup entries (etcd `keyloc/`, TCPStore) that
  an earlier run of this node published are not withdrawn, so a lookup can still name this node
  for a key it no longer has; the load is `NOT_FOUND` (see `delete.md`, limitations).
- `replay_existing_keys` still works; it announces nothing because no key was recovered.

## Ephemeral index

By default a delete that removes a key forces a checkpoint of every disk it touched before it
completes: the freed extent stays quarantined until a durable snapshot no longer names the key,
so a crash can never recover a key whose extent already holds another value. With
`ephemeral_index=True` (Python config key; Rust `AgentConfig::ephemeral_index` and
`LocalG3Config::ephemeral_index`; default `false`) the index of the local disks lives in
memory only, for a cache that does not need its keys after a crash:

```python
agent = Agent({"name": "n0", "clean_start": True, "ephemeral_index": True,
               "disks": [{"path": "/mnt/nvme0/pool.bin", "create": True, "capacity_bytes": 1 << 40}]})
```

- A delete (and an eviction) completes once the key left the index and its running reads
  finished; no snapshot is written and the freed space is allocatable at once (`free_bytes`).
- No routine snapshot is written (`disk_snapshot_interval_ms` has no effect) and `checkpoint()`
  fails. A snapshot taken while extents are reused at once could later be recovered with keys
  whose extents hold other values, so none is taken while the Agent serves requests.
- `clean_start` is required (`ValueError` otherwise): it makes the empty snapshot of a new
  incarnation the only durable one, so a crash, power loss or kill loses every local key and
  the next start, with or without `clean_start`, opens the disks empty. A deleted key can
  therefore never reappear after a crash; nor can any other key of that run.
- A CLEAN close drains all operations and then writes one snapshot of the final index, as in
  the default mode, so a later start without `clean_start` recovers those keys. A DISCARD
  close writes the RESET marker as usual.
- Key lookup entries (etcd `keyloc/`, TCPStore) that a crashed run published stay, as with
  `clean_start`: a lookup can name this node for a key it lost; the load is `NOT_FOUND`.

## Admission

`batch_store` accepts a nonempty batch of distinct ASCII identities with no fixed
object-count limit. Each object has a buffer:

- within one registered region. The length is not limited by `staging_slot_bytes`: local
  disk I/O moves the bytes between the buffer and the disk and holds no staging slot. Only
  the disk's data area and its free contiguous space limit an object (a value longer than the
  data area is `ERROR` on store and evicts nothing; nothing was stored, so `NOT_FOUND` on load). Remote stores and loads copy through
  staging slots: an object longer than one slot is `ERROR` there;
- with direct I/O on any disk, a 4096-byte-aligned address and a length that is
  a multiple of 4096 (otherwise `ValueError` before acceptance); with buffered
  I/O any address and length;
- store sources may overlap each other, also within one batch, but not a buffer
  of a nonterminal load; a load buffer may not overlap a nonterminal store
  source.

Like loads, stores need the Agent's one `register_memory` call first
(`RuntimeError` otherwise). The batch keeps its buffer reservations and
registration references until it is terminal. Without disks the batch is
accepted and every object is `ERROR`.

## Disk choice

The Agent never stores one identity twice at the same time: `batch_store`
rejects the whole batch (`ValueError`) if any identity belongs to a nonterminal
store. It checks this on its executor before taking a lock, and the identities
are free again once the store is terminal. Only local G3 `BUSY` (for example an
identity being removed) still fails a single object with `ERROR`.

Each object goes to exactly one disk. `LocalStorer` asks local G3 where the
identity is readable. An identity on a disk already is
sent to that disk only: the same length succeeds without I/O, another length is
`ERROR`.

Other objects take candidate disks from `StorePlacement::candidates`:

- The NUMA node of an object is that of the registered region holding its
  source: the fourth element of its `register_memory` entry
  (`BufferDescriptor::numa_node`), or the Agent's `numa_node` when the region
  has none.
- With a NUMA node that some disk has, the disks on that node come first in
  round-robin order, then all other disks (also rotated) as fallback. Disks
  without NUMA node are only fallback for hinted stores.
- Without NUMA node, or with a node no disk has, all disks rotate with one
  shared position, so every disk has the same chance.

Round-robin positions advance per object and live as long as the Agent, so the
objects of one batch, and of consecutive batches, spread over the disks.

## Rounds

The task reads every disk's free bytes once. Each round, every unfinished
object takes its next candidate that is healthy and has room for its length
rounded up to the disk's `unit_bytes`; the reservation is subtracted from the
free bytes for the rest of the task. An object without such a candidate is
reconsidered after the current round, so a full disk fails only objects that no
other eligible disk can take. Final space results are based on live allocator
state after the retry and eviction attempts.

All objects of a round go to local G3 in one `store` call. Local G3 fails a
whole batch when one item fails, reporting the others `CANCELLED`:

| G3 item status | Next step |
|---|---|
| `SUCCESS` | `SUCCESS`, owner is this Agent |
| `CANCELLED` | retry on the same disk in the next round |
| `BUSY` | `ERROR` (another writer holds the identity) |
| `DISK_FULL`, `FRAGMENTATION_FULL` | try another eligible disk; reconsider after reclamation or rollback |
| `IO_ERROR` | mark the disk failed; try another candidate |
| other (for example size bounds) | next candidate |

An existing identity has only its holding disk as candidate. A rejected G3
batch, or a round in which every item was cancelled, ends the task with `ERROR`
for the remaining objects. Every submitted write finishes before the task
returns; cancellation does not interrupt stores.

## Eviction

`eviction_policy` (`{"type": ..., "high_watermark": f, "low_watermark": f}`, native
`AgentConfig::eviction`) lets local disks make room for new stores. It follows the
structure of the placement policy: `StoreReclaimer` orders the keys of each disk
(`NoReclaimer` for `NONE`, the default, the clock-scan reclaimer for `LRU`; created by
`make_store_reclaimer`) and a `DiskReclaimer` removes them: `NoDiskReclaimer` (`NONE`) never evicts,
`LruDiskReclaimer` evicts in the order. `make_disk_reclaimer` creates one for every Agent, so `LocalStorer`
never checks for null or for the policy. Only local disks are
reclaimed; every Agent evicts on its own disks, also for stores served for peers.

- **Recency.** `TrackedLocalG3` wraps the local G3 for all tasks: a successful load or
  store of a key (also one served for a peer, and a repeated store) makes it the newest
  key on its disk. The order is per disk and lives in memory. After a restart the
  recovered keys are entered at startup (`TaskFactory::seed_eviction`) as the oldest, in
  index order.
- **On demand.** When no candidate disk has room for an object, `LocalStorer` asks the
  `LruDiskReclaimer` to evict on the first usable candidate disk, then tries it again. The
  keys of the same store call are never evicted, and a call asks each disk at most three
  times (a fragmented disk may need more than the missing bytes). Objects larger than a
  disk evict nothing. `reclaim` returns `NOT_POSSIBLE` when the space cannot be made (always for `NoDiskReclaimer`, or without
  enough evictable keys); the disk then counts as full and the object is `ERROR`.
- **Watermarks.** The fractions of a disk's data capacity. After a store call that
  succeeded, a background pass evicts from every disk holding more than
  `high_watermark` (default 0.9) until it holds at most `low_watermark` (default 0.8);
  on-demand eviction also frees down to `low_watermark`. `low_watermark` 1.0 is valid: no
  background pass runs (`high_watermark` is ignored) and on-demand eviction frees only the
  bytes the store needs. Passes do not overlap. They
  run on the Agent executor and stop at close.
- **Removal.** Victims are removed with `LocalStorage::remove`, which hides the key and waits
  for its readers; keys that are busy are skipped. Each removed key is reported as
  `REMOVED` to the key-change callback and ETCD, which drops the disk ID from `keyloc`
  (see [remote keys](remote_keys.md)). A store holds the [key lock](delete.md#ordering) of its keys from before its first disk operation until its `STORED` report finished, and an eviction holds the lock of a victim until its `REMOVED` report finished (it skips keys that are locked), so reports of one key keep the order of the disk. A failed report is logged and not retried; a
  peer that still finds the key gets `NOT_FOUND`.

## Direct and buffered I/O

Local G3 transfers exactly the value with buffered I/O, so stores read and
loads write only the caller's bytes. Disks opened with `direct_io` transfer
whole 4096-byte blocks at aligned addresses: stores read the source padding to
media (store lengths are already whole blocks), loads overwrite the padding of
the destination, which therefore has to lie within the registered region and is
reserved with the buffer.

## Tests

- Unit tests (no NIXL): `crates/ssd_pooling/src/placement/store_reclaimer.rs` (clock-scan order:
  touch, forget, seed, skip), `placement/store_placement.rs` (`StorePlacement` order),
  `task/store.rs` (routing by the node selector with a scripted remote storer; result merging
  in order; a failing remote owner and an item without a buffer as `ERROR`) and
  `task/requester/storer.rs` (the hold of the sources after a lost request).
- `crates/ssd_pooling/tests/task_local.rs` (NIXL POSIX): `LruDiskReclaimer` and `LocalStorer` against
  a real `LocalG3`: on-demand and background eviction, protection of the call's keys, `REMOVED`
  reports, access tracking, splitting of stores by the node selector.
- `crates/ssd_pooling/tests/etcd.rs` (needs `etcd`): evicted keys leave `keyloc` and are reported as
  `REMOVED`.
- `tests/test_api.py` (Python): validation (including `eviction_policy`) and diskless results,
  and the disk settings.
- `tests/test_store_load.py` (Python, NIXL): stores three unaligned values from caller memory,
  loads them into other memory, compares the bytes, and loads one again through a new Agent on
  the same disk; also round trips with unaligned buffers, persistence over a clean close,
  spreading over three disks, NUMA preference, full disks, direct I/O rules, conflicts with
  pending loads, and a batch with an identity being stored rejected whole. A skipped test
  fails the run (`tests/python_build_runner.py`).
