---
title: KVCR
description: No discovery or lookup, with add_peer and key-change callbacks.
---

This is how [KVCR](https://github.com/ai-dynamo/kvcr) (KV Cache Runner) uses SSD Pooling as its SSD tier (G3). KVCR embeds one Agent per
instance, on its own progress thread. KVCR owns the key index and the peer connections. SSD Pooling
stores bytes on the local disk and reads them from the local or a hinted remote disk.

Runnable example: `examples/recipes/kvcr.py`. It leaves out KVCR itself and shows the
Agent calls KVCR makes.

## What it sets

| Setting | Value | Why |
|---|---|---|
| `peer_discovery_method` | none | KVCR connects the peers itself with `add_peer`. |
| `key_lookup_method` | none | KVCR knows the owner of a key from its inventory and passes it in `location_hints`. Nothing is published or looked up. |
| `key_change_callback` | a callable that only queues the batch | KVCR learns which keys are readable (`STORED`) from the callback, not from the store result. The callback runs on a SSD Pooling thread: hand over, never block. |
| `replay_existing_keys` | `True` | After a restart the Agent reports the keys on its disk to the callback again, so KVCR rebuilds its SSD inventory. |
| `placement_policy` | `ALWAYS_LOCAL` | A store lands on this Agent's own disk. |
| `eviction_policy` | not set (none) | KVCR decides what to delete. |
| `disks[]` | one explicit path, `key_bytes: 256` | KVCR assigns the disk. Keys are the hex of the binary block key (up to 128 bytes, so up to 256 ASCII bytes), and every object is one block. |
| `staging_slot_bytes` | at least the block size | The Agent copies through its own staging pool. |
| `namespace` | `<model>.<layout>.hex-v1` | Identifies the model and layout of the cache. KVCR requires the `.hex-v1` suffix. |

Everything else keeps its default.

## The sequence

1. **Create the Agent** with the config above. The name is unique per KVCR lifetime
   (`<name>:<lifetime id>`), so a restarted KVCR is a different owner.
2. **Register the DRAM pool once.** `register_memory` receives every host extent in one list,
   before any I/O, and is never called again on that Agent. `close()` releases the registration.
3. **Replay marker.** `batch_exists([])` raises `RuntimeError` while the replay runs; retry until
   it is accepted. Acceptance means every replayed `STORED` batch has been processed by the
   callback. KVCR admits native work only after it has reconciled them.
4. **Publish the transfer metadata.** `info()["transfer"]` exists after the registration. KVCR
   sends it to the other KVCR instances over its own control channel, together with owner name
   and lifetime. The example writes one JSON file per Agent into a shared directory instead.
5. **`add_peer` on both sides.** Each Agent needs the metadata of the other. Until the owner has
   added the requester, its answers fail: a requester retries.
6. **Spill (store).** `batch_store` from the DRAM pool to the local disk. The store result
   says the bytes are on the disk. The `STORED` callback says the key is readable: only then
   KVCR advertises it.
7. **Load.** `batch_load` with `location_hints = [local agent, hinted owner]`, the local Agent
   first. A hint with the local Agent only reads locally; a remote-only hint would exclude the local disk.
   The hinted owner comes from the request hint KVCR gets from its router.
8. **Close.** After all handles are released, `close()`. A restarted Agent on the same disk
   replays its keys (`REPLAYED n`).

## Run it

Two processes, one directory. The names must differ.

```text
python examples/recipes/kvcr.py --role store --name owner    # terminal 1: spills 4 blocks, then serves
python examples/recipes/kvcr.py --role load  --name reader   # terminal 2: reads them from owner
```

The first prints `SET <key> -> owner` for each block and `STORED 4` once the four callbacks
arrived. The second prints `GET <key> <- owner`. Stop the first with Ctrl-D, then run
`--role store --name owner --count 0`: it prints `REPLAYED 4` and one `STORED` line for each key.
Other flags: `--dir DIR` and `--count N`.

## What you get

- No etcd or TCPStore traffic, and no dependency on either.
- The application (KVCR) controls placement, ownership and deletion.
- Restart recovery from the disk, through the replay.
