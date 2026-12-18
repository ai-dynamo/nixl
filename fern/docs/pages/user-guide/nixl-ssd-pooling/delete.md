---
title: Delete and Eviction
description: Remove keys with batch_delete and let local disks evict old keys with eviction_policy.
---

Keys leave the system in two ways. `batch_delete` removes keys you name. `eviction_policy` lets
a full local disk drop its least recently used keys to make room for new stores. Both announce
a `REMOVED` change for each key that leaves a disk.

## batch_delete

`batch_delete` removes keys from every disk that holds them, without changing a value.

### Owners

The owners of a key are the Agents whose disks hold it.

- With `location_hints`, the hints are the owners. The metadata provider is not asked.
- Without hints, the owners are the ones the provider lists for the key, plus this Agent's own
  disks. The read is fresh, so an owner whose store completed before the delete is not missed.
- Without a provider and without hints, only this Agent is an owner.

This Agent deletes on its own disks directly. Every other owner must be a known peer
(see `add_peer`); an owner that is not a peer gives `ERROR`. If the lookup fails, the key is
`ERROR`, but this Agent still deletes on its own disks.

An owner stops serving the key first, then updates the metadata, then answers.

### Results

Each key gets one result:

| Result | Meaning |
|---|---|
| `SUCCESS` | At least one owner deleted the key and none failed. |
| `NOT_FOUND` | No owner held the key. A repeated delete returns this. |
| `ERROR` | An owner failed, was unreachable, did not answer within 30 s, or the owners were unknown. |

The batch status folds the key results like `batch_exists`. Delete is idempotent: repeat it
after an `ERROR`. `cancel` does not stop a delete. Keys in one batch must be distinct;
a duplicate raises `ValueError` before any work starts. The result `owner` field is always
unset.

### Storing a deleted key again

Keys identify their content. A deleted key may be stored again only with the same value.
Never store another value under a deleted key.

## Eviction

`eviction_policy` is a dictionary:

```python
eviction_policy = {"type": "LRU", "high_watermark": 0.9, "low_watermark": 0.8}
```

| Key | Meaning |
|---|---|
| `type` | `NONE` (default) never evicts. `LRU` evicts least recently used keys. |
| `high_watermark` | Fraction of a disk's data capacity that starts a background pass. Default 0.9. |
| `low_watermark` | Fraction a pass frees down to. Default 0.8. |

Each Agent evicts only on its own local disks, also for stores it serves for peers.

- **On demand.** If no candidate disk has room for an object, the store evicts keys on a
  candidate disk and tries again. Keys of the same store call are never evicted. An object
  larger than a disk evicts nothing. If room cannot be made, the disk counts as full and the
  object is `ERROR`. With `NONE` this always happens when a disk is full.
- **Background.** After a successful store call, a pass evicts from every disk above
  `high_watermark` until it holds at most `low_watermark`. On-demand eviction also frees down
  to `low_watermark`. A `low_watermark` of 1.0 is valid: no background pass runs, and
  on-demand eviction frees only the bytes the store needs.
- **Order.** The order is approximate LRU. A successful load or store of a key, also one
  served for a peer, makes it recent. Keys used more often leave later. After a restart, the
  recovered keys count as the oldest.
- **Busy keys.** Keys that are being stored, deleted or read are skipped.

## Key-change callback

Both a delete and an eviction announce `REMOVED` for each disk that lost the key. A
`key_change_callback` sees it, in the order the disk saw the changes of that key (for example
`STORED`, `REMOVED`, `STORED`). The callback runs asynchronously and never slows a delete or a
served request. An eviction whose announcement fails is logged and not retried.

## Limitations

- There is no point at which a deleted key is guaranteed absent. An owner that is down or
  unreachable keeps the key, and that delete is `ERROR`.
- The metadata may briefly name an owner that already deleted the key. A reader then gets
  `NOT_FOUND` from that owner. If you keep your own index from the callback, expect this.
  `batch_exists` can report such a key as present until the entry is updated.
- An Agent that was offline during a delete and restarts from a checkpoint still holding the
  key serves it again. With `replay_existing_keys` it announces the key again. The same
  happens after a crash of an owner that deleted a key but did not checkpoint. With `ephemeral_index` (see
  [Stores and Loads](/nixl/user-guide/nixl-ssd-pooling/store)) a delete does not checkpoint and a crash loses all
  keys of the owner instead.
- A removal that cannot be announced is not retried. A repeated delete then returns
  `NOT_FOUND`, and the stale metadata entry stays.
- Delete by namespace or prefix is not offered.

See [Stores and Loads](/nixl/user-guide/nixl-ssd-pooling/store) for how stores place and
write keys, and [Key Location](/nixl/user-guide/nixl-ssd-pooling/key-location) for how owners
are found.
