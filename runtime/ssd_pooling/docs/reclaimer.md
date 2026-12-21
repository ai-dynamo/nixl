# Store reclaimer

The store reclaimer (`crates/ssd_pooling/src/placement/store_reclaimer.rs`) tracks every
stored key per device and picks the victims that `LruDiskReclaimer` evicts when a disk needs
room. It is an approximate LRU: a generational clock scan.

## Structure

Per device:

- `Vec<Slot>`, where a slot is the key (`Box<[u8]>`) and a one-byte age. The key exists once.
- An open-addressing `Vec<u32>` index from key hash to slot (no stored hashes, load factor
  1/8 to 3/4). It grows and shrinks with the number of keys.
- A clock hand over the slots.

Operations:

- `touch` tracks a new key with age 1 and raises the age of a known key by one, up to 3.
- `victims` moves the hand, lowers the age of each key it passes by one and returns keys of
  age 0, skipping the keys in `skip` (busy, in flight, protected) without aging them. A key
  that is not forgotten may be offered again. `victims` takes `&mut self` because it moves
  the hand.
- `forget` swaps the last slot into the freed one. Memory is returned after mass removal.
- `seed` tracks recovered keys with age 0, so they leave first, in the given order.

All state belongs to the agent thread (no locks). `touch`, `forget` and `seed` are O(1);
`victims` is amortized O(1) per returned key.

## Eviction order

The order is approximate: keys accessed more often (age up to 3) are chosen after keys
accessed less often, and keys of the same age leave in insertion order, not in exact access
order. A key accessed three times survives three passes of the hand after its last access.
Batches, watermarks, key locks and the G3 reclamation scope belong to `LruDiskReclaimer`
(`tracked_g3/reclaimer.rs`).

## Memory

Measured with a counting global allocator on 100 000 to 2 000 000 keys of about 21 bytes
(release build):

| | per key |
|---|---|
| Heap including the key bytes | about 55 B (63 B at 100 000 keys) |
| Beyond the key bytes (slot, index, spare capacity) | about 34 B |

After all keys are forgotten the reclaimer holds a few hundred bytes.
