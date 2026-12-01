# Slot allocation: proposal

This note describes how segments and staging are divided into slots today, the
problems this causes, and a proposal to divide them with a buddy allocator
while keeping today's slot identity.

## Problems

### Global segments: equal-share size classes

The Manager builds the slots of a Manager-owned (Global) segment at
registration (`global_slot_arena` in `crates/manager/src/service.rs`). Slot
sizes are powers of two from the segment's minimum to its maximum object size,
and every size class gets an equal share of the capacity, rounded down to a
multiple of the largest slot size. Slot counts are fixed at registration.

Example: a 500 GiB segment for values of 1 GB to 50 GB.

| Slot size | Slots |
| --- | --- |
| 1 GiB | 64 |
| 2 GiB | 32 |
| 4 GiB | 16 |
| 8 GiB | 8 |
| 16 GiB | 4 |
| 32 GiB | 2 |
| 64 GiB | 1 |

- 7 classes x 64 GiB = 448 GiB is usable; the last 52 GiB is never used.
- Only one value larger than 32 GiB can be stored at a time.
- At most 127 values fit, however small they are.
- Capacity does not follow the workload: 500 values of 1 GiB do not fit, and
  freeing small slots never creates room for large values.

Allocator bookkeeping itself is small (about 2 KB of Manager memory here) and
nothing is stored inside the segment. The cost is unusable capacity.

### Local segments: caller-supplied fixed layouts

An NSClient-owned (Local) segment is described by a `ClientSlotLayout`: per
segment, a `SegmentSlotLayout` with a `SlotIndexRange` and a list of
`SlotClassLayout`s (first index, count, capacity, offset, stride).

- **Fixed slot counts.** The caller fixes how many slots of each size exist,
  so Local segments have the same capacity problem as Global ones.
- **Hard to configure.** Admission checks many rules: class offsets and
  strides aligned to the segment's alignment, slots that hold the rounded
  minimum object, a largest slot that holds the rounded maximum object, one
  class per slot size, class indices inside the assigned range, a packed
  capacity that fits the segment, and free-list bookkeeping that can be
  represented. A segment's allocation constraints already say everything
  needed to build its slots.

Local segments are not yet enabled: NSClient startup rejects NSClient-authority
segments, and Manager registration accepts only Manager-owned segments. This
is the cheapest moment to change how Local slots are built.

### Staging: fixed classes

Staging is configured as size classes laid out one after another
(`[[staging.classes]]` with `count` and `size`; 16 x 64 KiB by default) and
served by the same size-class allocator.

- The mix of buffer sizes is fixed at configuration time; a burst of one size
  waits even when buffers of other sizes are free.
- Freeing small buffers never makes room for a large one.

### Constraint: slot identity

A `SlotRef` is `(peerId, slotIndex, poolEpoch, slotGeneration)`. The slot index
keys the slot table entry, which holds the state, generation, reader count,
offset and capacity. The generation advances when the slot is freed, so a
stale `SlotRef` is rejected. The slot table also requires that a reused index
keeps the same offset and capacity (`matches_slot_layout`).

Slot indices are unique per peer. The Manager numbers Global slots from 0, in
segment ID order, below `SlotIndex::FIRST_LOCAL` (2^63); Local slots use the
ranges configured at or above it.

An allocator that splits memory on demand covers the same bytes with slots of
different sizes over time. This proposal keeps the slot identity unchanged, so
every index must keep naming one fixed offset and capacity.

## Requirements

- Every slot index names one fixed offset and capacity; `SlotRef`, the slot
  table and the index ranges stay as they are.
- Stale references stay rejected: the generation advances once per occupancy,
  when the slot is freed.
- A slot is not reusable while any reader or quarantine holds it, and two
  allocated slots never share bytes.
- Slot bases are aligned and a slot never crosses a region boundary.
- Allocation and release are fast; setup may be slow.
- Bookkeeping is bounded, checked at registration or admission, and failure
  rejects the segment instead of aborting the process.

## Proposed Solution

**Buddy allocator.** Power-of-two blocks are split in halves on demand and
merged when both halves are free.

- Uses the whole segment: 500 GiB = 7 x 64 + 32 + 16 + 4 GiB roots.
- Seven 50 GB values fit instead of one, and 500 values of 1 GiB fit.
- Values still round up to a power of two: about 32% of the space holding
  values is rounding waste when sizes are spread evenly over 1 to 50 GiB.
- Splitting and merging take at most one step per block size,
  `log2(max / min)` (6 for 1 to 64 GiB).
- Every block the segment can be split into gets its own fixed index, so the
  slot identity is unchanged (see below).

| 500 GiB, 1 to 50 GB values | Current solution | Buddy allocator |
| --- | --- | --- |
| Usable capacity | 448 GiB | 500 GiB |
| 50 GB values that fit | 1 | 7 |
| 1 GiB values that fit | 127 | 500 |
| Slot indices | 127 | 990 |
| Rounding waste (even sizes) | high | ~32% |
| Fragmentation | none | small blocks keep large ones split |

### Slot indices

- The segment is cut into root blocks: as many blocks of the largest size as
  fit, then the rest in decreasing powers of two down to the smallest size.
- Every block a root can be split into, at every size, gets a fixed index.
  For example, blocks can be numbered by size, from the largest, and by
  position within each size. An index therefore always names the same offset
  and capacity, as the slot table requires.
- A block and its halves overlap but have different indices, each with its
  own generation. The allocator never allocates a block together with any of
  its halves, so two allocated slots never share bytes.
- A root that splits into `k` smallest blocks has `2k - 1` blocks, so a
  segment needs `2 * (number of smallest blocks) - (number of roots)` indices,
  just under `2 * capacity / smallest slot size`. For the example that is
  2 x 500 - 10 = 990 (seven trees of 127 blocks, then 63, 31 and 7).
- Global segments: the Manager numbers the blocks of a peer's segments from 0
  in segment ID order, below `FIRST_LOCAL`, as today.
  `max_global_slots_per_peer` counts possible blocks; a segment that needs
  more indices than the budget allows is rejected rather than given coarser
  blocks. The default of 1,048,576 stays.
- Local segments: the configured `SlotIndexRange` must hold the segment's
  number of possible blocks; its blocks are numbered from the range's first
  index.
- Staging allocations are handles, not slots, so their indices identify
  nothing outside the NSClient.

### Allocator behaviour

- A request takes the smallest free block that fits, the lowest one among
  blocks of that size, and splits it in halves down to the needed size, so
  small values fill already split blocks and the small roots first.
- A released block merges with its buddy while the buddy is free.
- Each size keeps the set of its free blocks; each block has an allocated
  flag for release and quarantine checks.
- Bytes after the last smallest root are unused.
- Bookkeeping is reserved fallibly; a segment too large to track is rejected
  instead of aborting the process.

Example: a 256-byte root with 64-byte smallest blocks.

```text
Allocate 60 bytes (needs a 64-byte block); only the 256-byte root is free:

  [               256 free               ]   take the root, split it
  [     128 free     ][     128 free     ]   keep the left half, free the right
  [64 used ][64 free ][     128 free     ]   split again; allocate the left 64

Release the 64-byte block:

  [64 free ][64 free ][     128 free     ]   its buddy is free: merge
  [     128 free     ][     128 free     ]   the 128 buddy is free: merge
  [               256 free               ]   a root: stop
```

A block's buddy is the other half of the same parent, so a block at position
`p` among blocks of its size has its buddy at `p ^ 1` and its parent at `p / 2`.
Merging stops at a root or at the first buddy that is not free; a buddy that is
allocated, split or quarantined keeps the parent split.

### Runtime complexity

Let `L` be the number of block sizes, `log2(max / min) + 1` (7 for blocks of
1 to 64 GiB), and `n` the number of free blocks of one size.

- **Allocate:** find the smallest size with a free block, take its lowest free
  block, then split at most `L - 1` times, each split adding one free half.
  Each size's free bitmap has layers of one bit per word below, up to one
  word, so a bitmap operation reads one word per layer, `log64(n)` words (5
  for 2^26 blocks). With a non-empty-levels bitmask, this is `O(L log64(n))`.
- **Release:** clear the allocated flag, then merge at most `L - 1` times, each
  merge removing the buddy from its free bitmap and moving up one size. This is
  also `O(L log64(n))`.

`L` is fixed by the segment's object sizes and does not grow with the segment
size or the number of stored values. Today's size-class allocator is
`O(number of classes)` to find a class and `O(1)` to take or return a slot.

### Configuration

- Global segments use their allocation constraints, as today. A Manager option
  can keep equal-share size classes for Global segments; buddy is the default.
- Local segments are configured by their allocation constraints and their
  index range; class layouts go away.
- Staging is configured by its length and its smallest and largest buffer
  sizes, for example `[staging] length, min_buffer, max_buffer`, with defaults
  that match today's 16 x 64 KiB (1 MiB of 64 KiB buffers). This replaces
  `[[staging.classes]]`.

### Behaviour to be aware of

- A freed slot returns to the allocator only after its last reader completes,
  so its bytes cannot merge into a larger block before that.
- A quarantined or retired block stays allocated and keeps its parent blocks
  split until it is reconciled.
- Values still round up to a power of two.
- A segment with a tiny minimum object size and a large capacity can exceed
  the slot index budget and be rejected.
- `StagingPool` relies on "a free buffer never has a fitting waiter". With
  buddy, a released buffer that fits no waiter is freed and may merge with its
  free buddy into a block that a waiter does fit, so the pool must offer the
  merged block to the first waiter that now fits. Before the release every
  free block was smaller than every waiter, and the merged block is at most
  twice the largest of them, so at most one waiter can fit it: a release still
  wakes at most one operation, and the callers do not change.

## Drawbacks

- **Rounding waste.** Every value takes a power-of-two block: about 32% of the
  space holding values is lost when sizes are spread evenly over 1 to 50 GiB, and
  almost half for a value just over a power of two. Size classes round the
  same way, but buddy does not remove it.
- **Fragmentation.** A small value keeps its whole root split, so free space
  can be plentiful while no large block is free. A long-lived, quarantined or
  retired small block can keep a largest block unavailable indefinitely.
  Taking the smallest fitting block, lowest address first, limits this but
  does not prevent it.
- **Delayed reuse.** A cleared value's block merges only after its last reader
  completes, so large values can wait on readers of unrelated small values in
  the same root.
- **More slot indices.** Indexing every possible block needs just under twice
  as many indices as smallest blocks, so `max_global_slots_per_peer` is reached
  sooner, and a segment with a tiny minimum object size and a large capacity is
  rejected where size classes would drop their smallest classes. The slot table
  keeps an entry for every index that has been used, so its size can grow
  towards that count.
- **Slower operations.** Allocate and release take `O(L)` splits or merges
  instead of today's `O(1)` slot take and return, and the split and merge logic
  is more code to get right than a free list per class.
- **Configuration changes.** The staging configuration format changes
  (`[[staging.classes]]` goes away), so existing config files must be updated.
  Local ranges must be sized for every block of their segment, and segment
  admission becomes stricter: the capacity must hold one slot of the largest
  power-of-two size.
- **Two allocators.** Keeping equal-share size classes as a Manager option
  leaves two allocator implementations to maintain and test.

## Changes needed

### `crates/allocator`

- Add the buddy layout (immutable geometry: roots, block counts, number of
  indices, block index to offset and capacity) and the buddy arena (free
  blocks per size, allocated flags, allocate, release, `is_free`, capacity
  snapshot). Snapshot rows are per block size; blocks of different sizes
  overlap, so a row's total counts every possible block of that size.
- Let `GlobalSegmentAllocator` hold either the buddy arena or the size-class
  arena through an enum, dispatched statically.
- Switch `LocalAllocator` and `LocalSegmentAllocator` to the buddy arena for
  staging and the Local segment.

### `crates/manager`

- `service.rs`: add the layout option to `ManagerConfig`; at registration,
  build each Global segment's buddy layout from its constraints and number its
  blocks after the previous segment's, within the budget.
- `business.rs`: export the layout option.
- The slot table and slot identity are unchanged.

### `crates/nsclient`

- Local segments: `SegmentSlotLayout` keeps its index range and drops its class
  layouts. Admission checks that the range starts at or above `FIRST_LOCAL`,
  does not overlap other ranges, and holds the segment's number of possible
  blocks. The class-layout rules and their `CoreError` variants go away.
- Segment admission checks that the capacity holds one slot of the largest
  size (the power of two above the maximum object), as the Manager does,
  instead of only the maximum object rounded to the alignment.
- Staging: `NsClientConfig::try_new` takes the staging buffer sizes instead of
  staging classes; add errors for invalid buffer sizes and for bookkeeping
  that cannot be allocated. The staging pool's largest value is the largest
  staging buffer.
- Update `settings.rs` and `nsclient.example.toml` for the new `[staging]`
  keys.
- Apply the merge rule above in `StagingPool`.

### Tests

- Allocator: fixed block indices (offset and capacity per index), split and
  merge order, merging back to the largest blocks after many small releases,
  quarantine keeping a parent split, invalid geometry, and bookkeeping that
  cannot be allocated.
- Manager: block counts and budgets, the size-class option end to end, and a
  PUT, GET, CLEAR and reuse cycle where a larger value takes a merged block.
- NSClient: Local range size checks, staging buffer admission, and a staging
  release whose merge wakes the waiter that now fits.
- Tests that assume a small test segment is a single slot need a segment that
  holds exactly one block of the test's value size.

### Docs

- `docs/manager-rpc-readme.md`, `docs/catalog-readme.md`,
  `docs/nsclient-core-readme.md` and `docs/nsclient-core-state-design.md`:
  slot layouts, the budget, Local layouts and the staging configuration.

## Open points

- **Index count.** Per-block indices need just under twice as many indices as the
  segment has smallest blocks. A Local range must be sized for that, so whoever
  writes the Local configuration has to compute the block count (for example,
  8 x 255 = 2040 indices for 1 KiB with blocks of 1 to 128 bytes).
- **Second allocator.** Keeping the Global size-class option means two
  allocator implementations remain.
- **Rounding waste.** Power-of-two rounding remains; an exact-size allocator
  would need a different slot identity.
