---
title: Stores and Loads
description: Write objects to SSDs of this or another Agent, choose placement, and load them back.
---

`batch_store` writes whole values from your memory to SSDs. `batch_load` reads them back into your memory, from
this Agent's disks or from other Agents. Call `register_memory` once, before the first store or load, to register all
buffers (otherwise `RuntimeError`). Each object is one buffer inside one registered region. Objects stored to or
loaded from another Agent can be at most `staging_slot_bytes` long (default 32 MiB; longer ones are `ERROR`).
Local disk I/O uses no staging slot: only the data area of the disk and its free contiguous space limit a local
object (a value longer than the data area is `ERROR` on store). A batch is a nonempty set of distinct identities.
Storing an identity that is still being stored is rejected with `ValueError`.

With direct I/O on any disk (`direct_io`), the buffer address and length must be multiples of 4096, otherwise
`ValueError`. With buffered I/O any address and length work. A direct-I/O load writes whole 4096-byte blocks, so the
padding behind the destination must lie inside the registered region.

## Where an object is stored

The **first location hint** of an object picks the destination. Later hints are ignored for stores.

| First hint | Destination |
|---|---|
| none | decided by `placement_policy` |
| this Agent | this Agent's disks |
| another Agent | that Agent's disks over UCX |

`placement_policy` (`{"type": ...}`) applies only to objects without hints:

| Type | Behavior |
|---|---|
| `ALWAYS_LOCAL` (default) | this Agent's disks |
| `RR` | round robin over this Agent and the currently connected peers |
| `AUTO` | automatic choice; today the same as `RR`, the algorithm is not part of the API |

The policy ignores free space. There is no fallback: if the chosen Agent is unknown, not connected, full or failing,
the object fails and is not tried elsewhere. Without UCX, `RR` and `AUTO` store locally. A batch may mix local and
remote objects. Results come back in input order.

Storing an identity that already exists on the chosen Agent succeeds without I/O if the length is the same, and is
`ERROR` otherwise. A stored value is readable at once by local and remote loads and by `batch_exists`.

The result `owner` of a stored object names the Agent that holds it. The owner announces the key to the metadata
provider and calls its own key-change callback. Failed objects have no owner. Remote stores need the UCX plugin of
NIXL, and the owner needs your transfer metadata (published by `register_memory`, or given with `add_peer`).
`store_timeout_ms` (default 300000, `None` for no limit) bounds each remote store request.

Among several local disks an object goes to a disk on the NUMA node of its source buffer when one exists, and
the disks rotate so that objects spread evenly.

## Loading

A load reads local disks first. Objects not found there are fetched from other Agents:

- With `location_hints`: the hinted Agents other than this one, in hint order. The first Agent that delivers the
  object wins, and the result `owner` names it.
- Without hints: the owners that the key lookup method lists for the key (see
  [Key Location](/nixl/user-guide/nixl-ssd-pooling/key-location)).

An object is `NOT_FOUND` when every source consulted confirmed absence, including the local disks. It is `ERROR`
otherwise: unknown or unconnected peer, failed lookup, length mismatch, owner error or timeout. `ERROR` means
unknown, not absent.

Remote loads need the UCX plugin of NIXL; without RDMA hardware UCX runs over TCP. The owner reads the value into its
staging memory and writes it into yours. With `direct_receive=True` (default) it writes straight into your buffers.
With `False` it writes into staging slots and the Agent copies the data into your buffer, so your buffers are never
exposed to other Agents. The owner writes exactly the value length.

`load_timeout_ms` (default 30000, `None` for no limit) bounds each remote load request. A request without a reply
fails its objects with `ERROR`. With `direct_receive=True` the batch then stays in progress until the owner can no
longer write into your buffers.

## Result statuses

| Status | Meaning |
|---|---|
| `SUCCESS` | stored or loaded; the result names the `owner` |
| `NOT_FOUND` | load only: no consulted source has the key |
| `CAPACITY_FULL` | store only: no eligible disk has enough free space |
| `FRAGMENTATION_FULL` | store only: enough free space in total, but no large enough contiguous extent |
| `ERROR` | any other failure, such as no disks, a bad owner or a timeout |

The batch status is `ERROR` if any object fails. Free space of different disks is never combined.

## Disks

`disks` is a list of dictionaries. Other keys raise `ValueError`.

| Key | Meaning | Default |
|---|---|---|
| `path` | regular file or block device (required) | none |
| `create` | create the file if missing | `False` |
| `capacity_bytes` | size of a created disk | `0` |
| `unit_bytes` | allocation unit | `65536` |
| `min_object_bytes` | smallest object | `1` |
| `key_bytes` | maximum key length | `256` |
| `numa_node` | NUMA node of the disk | none |

Two Agent-wide keys apply to every disk. `direct_io` bypasses the page cache. `io_backend` selects `"aio"` (default)
or `"uring"`; `"uring"` fails at start where io_uring is unavailable. Without any disk, every store is `ERROR`.

Disks are opened without `O_SYNC`; the Agent issues `fdatasync` where it needs durability. With buffered I/O
(no `direct_io`) and `execute_threads` 0, the kernel copies a write in the Agent thread, so a multi-GiB value can
block the Agent for seconds and a remote store of it can be lost. Use `direct_io` or `execute_threads` above 0 on
Agents that serve values of that size.

## Restart and clean start

By default an Agent recovers the keys of the last checkpoint of every disk at startup. With `clean_start=True`
(default `False`) it starts with empty disks instead:

```python
agent = Agent({"name": "n0", "clean_start": True,
               "disks": [{"path": "/mnt/nvme0/pool.bin", "create": True, "capacity_bytes": 1 << 40}]})
```

- It applies to every disk of this Agent, at construction only; it is not remembered for the next restart.
- Old keys never come back, also after a crash during startup. The payload area is not overwritten.
- The disk file must still match the configuration. A corrupt or mismatching file is rejected, not reformatted.
- Key lookup entries published earlier are not withdrawn. A lookup can still name this Agent for a key it no longer
  has; the load is then `NOT_FOUND`.

## Ephemeral index

By default a delete that removes a key forces a checkpoint of every disk it touched before it completes, so a
crash can never recover a key whose extent already holds another value. With `ephemeral_index=True` (default
`False`) the index of the local disks lives in memory only, for a cache that does not need its keys after a crash:

```python
agent = Agent({"name": "n0", "clean_start": True, "ephemeral_index": True,
               "disks": [{"path": "/mnt/nvme0/pool.bin", "create": True, "capacity_bytes": 1 << 40}]})
```

- A delete (and an eviction) completes once the key left the index and its running reads finished. No snapshot is
  written and the freed space is allocatable at once.
- No routine snapshot is written (`disk_snapshot_interval_ms` has no effect) and `checkpoint()` fails.
- `clean_start` is required (`ValueError` otherwise). A crash, power loss or kill loses every local key, and the
  next start opens the disks empty. A deleted key can therefore never reappear after a crash.
- A CLEAN close writes one snapshot of the final index, so a later start without `clean_start` recovers those keys.
  A DISCARD close writes the RESET marker as usual.
- Key lookup entries that a crashed run published stay, as with `clean_start`: a lookup can name this Agent for a
  key it lost; the load is then `NOT_FOUND`.

## Eviction

Set `eviction_policy` to let disks evict old keys to make room for new stores; see
[Delete and Eviction](/nixl/user-guide/nixl-ssd-pooling/delete).
