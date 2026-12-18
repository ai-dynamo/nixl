# Delete

`batch_delete` removes keys from the system without changing a value. A key can be stored again after a delete only with the same value; the system does not
guarantee that a deleted key is absent afterwards (see Limitations).

## Principles

- Only the owner of a key (the Agent whose disk holds it) changes the metadata about it, and
  only about itself: it removes its own disk from the key's location set (`keyloc`, see
  [remote keys](remote_keys.md)) by announcing `REMOVED` (see [key changes](key_changes.md)).
- The metadata follows what an Agent can serve: the owner stops serving the key first and
  announces afterwards. For a short time the metadata may name an owner that already deleted
  the key; a reader then gets `NOT_FOUND` from the owner. Applications that keep their own index
  from the key-change callback must tolerate this.
- Keys are stable identifiers of their content. A key may be stored again after a delete, but
  only with the same value.

## Flow of `batch_delete`

```text
requester                          metadata                     owner (each one)
 | owners of the keys?  ---------->   |
 | <------- location sets ----------  |
 | DELETE_BATCH (P2P control channel) -----------------------> stop serving, remove from local G3
 |                                                              REMOVED  -------> metadata
 |                                                              REMOVED  -------> key-change callback (async)
 | <------------------------ DELETE_REPLY ---------------------  (after the metadata update)
 | batch SUCCESS / NOT_FOUND / ERROR
```

1. **Owners.** With `location_hints` the hints are the owners and the metadata provider is
   not asked. Without hints the owners are the ones the provider lists for the key (ETCD
   `keyloc`, TCPStore record, or the Python lookup callable) plus this Agent's own disks. The
   lookup is the provider's non-stale read (`RemoteKeyLookup::find_remote_fresh`: ETCD reads
   linearizably, where a GET's `find_remote` may read a lagging replica), so an owner whose
   announcement completed before the delete is not missed. Without
   a provider and without hints only this Agent is an owner. A lookup failure makes the key
   `ERROR` (the owners are unknown), but this Agent still deletes on its own disks.
2. **Requests.** This Agent deletes on its own disks directly (no message to itself). Every
   other owner gets one `DELETE_BATCH` with its keys ([peer RPC](rpc.md)); an owner that is not
   a known peer is not sent to (`ERROR`).
3. **Owner.** `LocalDeleter` (`task/local_deleter.rs`) locks the keys, looks up the disks
   that hold each key and removes it from all of them with `LocalStorage::remove`: the key leaves
   the index (`exists`, loads and peer requests no longer find it) at once, the call waits for
   running reads of it, then the extent is free. Removal is in the index only: the record on the
   disk file is rewritten at the next checkpoint or CLEAN close, the payload bytes stay until
   overwritten. Then the owner announces `REMOVED` to the provider and to its callback, and only
   then answers. Each announced disk is one `REMOVED` change of that disk.
4. **Result.** Per key: `SUCCESS` an owner deleted it and none failed; `NOT_FOUND` no owner held
   it (so a repeated delete is `NOT_FOUND`); `ERROR` an owner failed (could not remove, or could
   not announce), was unreachable, did not answer within 30 s, or the owners were unknown.
   `owner` is always unset. The batch status folds the statuses like `batch_exists`. Delete is
   idempotent: after an `ERROR` it can be repeated. `cancel` does not stop a delete.
   Identities must be distinct: `batch_delete` rejects a duplicate at admission (`ValueError`),
   before any work is queued; the owner side assumes distinct keys and the local store refuses a
   batch with a duplicate as a whole (`ERROR`).

An owner announces what it removed and assumes that the metadata agrees with its disks. One that
removed a key but failed to announce it answers `ERROR`, and a repeated delete finds the key
absent (`NOT_FOUND`) and announces nothing: the stale `keyloc` entry stays; nothing reconciles
the metadata with the disks.

A store whose `STORED` announcement fails is `ERROR` and takes the value it wrote off the disk
again (announcing `REMOVED`, best effort), so a value that the metadata does not know cannot
survive a delete. A key that was readable before the store keeps its value.

## Ordering

Operations on the local disks must be reported to the metadata in the order the disk saw them. `TrackedLocalG3` holds the *key locks*
(`tracked_g3/key_locks.rs`): a task that changes a key on the disks — a store (`LocalStorer`),
a delete (`LocalDeleter`) or an eviction (`LruDiskReclaimer`) — holds the key's lock from
before its first disk operation until its announcement finished.

- Two tasks on one key are serialised, so their announcements reach the metadata and the
  callback in the order the disk saw the changes (store, delete, store: `STORED`, `REMOVED`,
  `STORED`). The callback sequence numbers follow that order; the callback itself runs
  asynchronously on its own thread and cannot slow a delete or a served request.
- A store of a key whose delete (or eviction) is still announcing waits for it, so a `STORED`
  never overtakes the `REMOVED` of an earlier removal, and a delete never overtakes the
  `STORED` of an earlier store.
- Batches take their locks in key order, so overlapping batches cannot deadlock. Eviction
  never waits: it skips keys that are locked and takes other victims.
- Loads do not lock. A load that already reads the key finishes (the removal waits for it);
  a load that starts after the key left the index gets `NOT_FOUND`.
- The metadata does not order announcements of different Agents: `STORED` of one owner and
  `REMOVED` of another commute (ETCD updates are compare-and-swap on the location set).

## Limitations

- No point at which a key is guaranteed absent: an owner that is down or unreachable keeps the
  key (the delete is `ERROR`), and the metadata may name a deleted copy for a short time.
- An Agent that was offline during a delete and restarts from a checkpoint that still holds
  the key serves it again; with `replay_existing_keys` it announces it again. The disk has no
  journal, so the same happens after a crash of an owner that deleted but did not checkpoint.
  Keys must be content identifiers for this to be harmless; do not store another value
  under a deleted key.
  With `ephemeral_index` (see [store](store.md), "Ephemeral index") a delete does not
  checkpoint and a crash loses all keys of the owner instead.
- A removal that cannot be announced is not retried and not repaired (see above). `batch_exists` can report a deleted key as present while the
  stale entry lasts; a load of it is `NOT_FOUND`.
- Deleting by namespace or prefix is not offered.

## Tests

- `tracked_g3/key_locks.rs` (unit): blocking, ordering, `try_lock`, dropped waiters.
- `peer/wire.rs`, `peer/dispatcher.rs` (unit): the `DELETE_BATCH` codec and validation.
- `tests/task_local.rs` (NIXL POSIX files): `LocalDeleter` (removal, repeated keys, a duplicate
  key rejected as a whole, failing announcement, no storage), delete against slow `REMOVED` reports of a delete,
  an eviction and a store, eviction skipping a key that is being stored, and a randomised
  race of stores and deletes of one key that checks the order of the reports against the disk.
- `tests/etcd_serializable.rs`: the owner lookup of a delete reads linearizably.
  `task_local.rs` also covers the undo of a store whose announcement failed.
- `tests/peer_rpc.rs`: `DELETE_BATCH` between two Agents (statuses, invalid identities, failing
  owner, unknown peer, splitting at the wire count).
- `tests/test_delete.py` (etcd, owners in subprocesses): delete from a requester, every owner
  in the metadata, hints, unreachable owner, metadata failure; `tests/test_key_change.py`:
  the callback sequence around a delete. `test_delete.TcpStoreDeleteTest` (through
  `tests/with_tcpstore.py`, libuv and legacy server) deletes against the TCPStore provider: each
  owner empties its own record, and a store refills it.
