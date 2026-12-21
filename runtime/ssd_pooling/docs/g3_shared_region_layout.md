# G3 shared index region

A Guard-owned Linux memfd holds the live key hash table, first-fit allocator,
and protection records. An Agent uses the structures directly during normal
operation and after clean takeover. The selected G3 v2 SSD snapshots supply
recovery when the shared image is absent or unusable.

## Descriptor and ownership

The descriptor consists of the region FD, byte offset, length, and expected
`RegionAssignment`. The assignment binds an opaque group and namespace of
up to 256 bytes each, a 32-byte compatibility digest, and the ordered devices.
Each device binds a 32-byte Linux FD identity, a 16-byte v2 incarnation,
its validated v2 geometry, minimum object size, and maximum key length.
`device_identity` derives the identity from `fstat` on the opened
device. Bytes 0–7 are `G3DVID01`. Byte 8 is 1 for a regular file or 2 for a
block device. Bytes 9–15 are zero. For a regular file, offsets 16 and 24
store `st_dev` and `st_ino` as little-endian u64 values. For a block device,
offset 16 stores `st_rdev` and offset 24 is zero. These identities are
scoped to the host and backing-file lifetime. The v2 incarnation binds a
particular provisioning of the device.

`RegionMapping::map` consumes the owned FD on success or failure. It validates
alignment, checked end offset, address-space limits, and backing file size. It
requires `F_SEAL_SHRINK` and `F_SEAL_GROW` before measuring the file size.
An FD transferred with SCM_RIGHTS must be received with close-on-exec
atomically.

Hold the exclusive G3 fence and keep access exclusive for the mapping's
entire lifetime. Drop unmaps the range and closes the FD before the caller
releases the fence. A new lease requires a new mapping and validation. The
intended Agent owner holds the mapping through close and reader and transfer
retirement.

Mapping range errors surface as I/O errors. `InvalidDescriptor` rejects an
invalid expected assignment. `Damaged` covers unsupported layouts, short
regions, corrupted bytes, and structurally invalid records.
`AssignmentMismatch` identifies a structurally valid header with a different
assignment.

## Agent options

Rust callers pass an owned `IndexRegionDescriptor` to
`SsdPoolingAgent::new_with_index_region(config, descriptor)`. Python callers
pass a descriptor dictionary to `Agent(config, index_region=descriptor)`.
The Python binding duplicates the caller's FD with close-on-exec before
starting the Agent. The caller can close its own descriptor after
successful construction while the Agent owns the duplicate and mapping.

Both constructors require existing v2 media and a size-sealed region. Set
`require_existing_v2` and disable `clean_start` and `ephemeral_index`.
Agent startup verifies the ordered opened devices, their identities and
incarnations, and their geometry before modifying disk authority or seeding
the region. Use `CLEAN` close for a mapped Agent. It drains accepted work and
releases the mapping after the native resources retire. A rejected
`DISCARD` leaves the Agent open for `CLEAN` close.

The caller supplies exclusive region access for the Agent lifetime. The
Guard must hand over the SSD assignment before another process opens the
region. Every intervening writer must maintain the region or invalidate and
retire it before disk-only mutation or extent reuse. Applications can omit the
descriptor to use ordinary disk-only storage.


## Live layout

Allocate a fresh region using `live_index_region_bytes(data_units)` in Rust
(`ssd_pooling::agent`) or Python (`nixl.ssd_pooling`). The counts are ordered
post-v2 device data units. Seal the file against growth and shrinkage and pass
the returned page-aligned byte length in the descriptor.

`G3LIVE01` starts with fixed group metadata and the assignment directory.
Descriptor-derived device sections contain the progress counters, hash table
and stable record arena, first-fit run tree and exact allocation claims,
and eviction clock. The group also has a dense prefix for outstanding
protection records. All references within the region are byte offsets, unit
numbers or slot indices. The local Agent owns reader leases, in-flight native
requests and transient checkpoint capture deltas.

The clean path acquires the generation and checks the directory, table and
allocator roots and outstanding claims. It validates the selected encoded
SSD snapshot checksum without decoding its records and retires old authority
before releasing protected extents. It attaches the existing table and
allocator with no full key walk. Accessed buckets, records and allocator
nodes are validated as they are used. Detected corruption poisons the region
so a subsequent owner can rebuild from validated v2 authority. A checksummed
root can be checked during startup without reading every arena slot.

Dirty recovery streams the selected v2 snapshot records into the shared
hash table and extent allocator. All actual device assignments are checked
before modifying the region. The owner keeps the region dirty through
record and checksum validation and authority retirement. It publishes the
replacement image after these steps succeed. An interrupted or rejected
rebuild leaves the region dirty so a fenced owner can retry from SSD.

Native store reservation, payload completion, key removal and extent release
publish changes across these structures under the same group commit word.
The mapped eviction clock uses arena slots and does not seed a separate key
order on startup. An explicitly requested catalog replay still enumerates
the keys to report them.

Existing descriptors sized for the record-publication layout remain
supported. The following sections describe that layout.

## Capacity and alignment for the record-publication layout

Layout version 1 reserves a 4096-byte group header, 256 bytes per device,
640 bytes per mapping, and 64 bytes per protection record. Each section
begins on a 4096-byte boundary. `RegionLayout::for_data_units` accepts the
ordered post-v2 data-unit counts for 1–128 devices with at least one unit
each. It checks the arithmetic and alignment rounding. `D` is the device
count and `U` is the sum of post-v2 data units.

```text
devices     = 4096
mappings    = align4096(devices + 256 * D)
protections = align4096(mappings + 640 * U)
region_size = align4096(protections + 64 * U)
```

Each section holds at most `U` records. Each mapping and protection spans at
least one unit. Validation requires device-scoped disjoint physical extents
across both occupied sections. Exceeding either capacity must fail before
committed bytes change. Sizing reserves address space. The occupied prefixes
determine which pages need access. The two sections reserve 704 bytes per
unit, about 17.2% of a 4 KiB unit, plus header, directory, and padding.

| One-device example | Data units | Mapping offset | Protection offset | Region bytes |
| --- | ---: | ---: | ---: | ---: |
| Plan 02 lifecycle fixture, 4 KiB units | 7 | 8,192 | 16,384 | 20,480 |
| Plan 02 serving fixture, 1 MiB units | 22 | 8,192 | 24,576 | 28,672 |
| Representative target, 1 MiB units | 3,600,000 | 8,192 | 2,304,008,192 | 2,534,408,192 |

The serving fixture has 20,480-byte v2 snapshot regions and a 1 MiB data
offset. The target row uses representative post-v2 geometry. Deployment
geometry must come from the assigned devices.

## Byte encoding

Integers are unsigned little-endian. Reserved bytes are zero. CRC32C detects
accidental damage.

| Group header field | Offset | Width |
| --- | ---: | ---: |
| Magic `G3REGN01` | 0 | 8 |
| Layout version | 8 | 4 |
| Atomic commit word | 16 | 8 |
| Required region length | 24 | 8 |
| Immutable directory CRC32C | 32 | 4 |
| Device count | 40 | 8 |
| Mapping, protection section offsets | 48, 56 | 8 each |
| Mapping, protection capacities | 64, 72 | 8 each |
| Group, namespace lengths | 80, 88 | 8 each |
| Compatibility digest | 96 | 32 |
| Group, namespace bytes | 128, 384 | 256 each |
| Mutable group state | 640 | 32 |

The immutable CRC covers the page-aligned header and device directory with
the CRC field, commit word, and mutable group state zeroed. The 256-byte
device entries start at offset 4096. Within each entry, identity and
incarnation start at offsets 0 and 32. Capacity, unit size, post-v2 data
units, data offset, snapshot region size, and minimum object size occupy
eight bytes each at offsets 48, 56, 64, 72, 80, and 88. Maximum key length
occupies four bytes at offset 96.

The mutable group state holds eight-byte mapping count, protection count,
and generation fields at offsets 0, 8, and 16 within the block. A CRC32C at
offset 24 covers the block with the CRC field zeroed. The counts select dense
occupied prefixes. An occupied zero slot is damage. Readers skip slots
beyond the counts. The state generation must equal the clean commit
generation.

A 640-byte mapping slot starts with an eight-byte, one-based device ordinal.
The canonical 576-byte record used by v2 disk snapshots starts at byte 8.
The CRC32C at byte 584 covers the slot with the CRC field zeroed. Each record
binds to the assignment namespace. Validation checks duplicate keys, duplicate
allocation IDs, and overlapping physical extents per device.

A 64-byte protection slot starts with an eight-byte, one-based device ordinal.
First unit, unit count, removal cutoff, and flags occupy eight bytes each at
offsets 8, 16, 24, and 32. Flags encode kind in the low byte and authority
mask in the next byte. Kind 1 is a reservation and requires zero cutoff and
mask. Kind 2 is a retired extent and requires nonzero cutoff and mask 1–3.
The CRC32C at byte 40 covers the slot with the CRC field zeroed.

## Publication and reconstruction

Bit 0 of the commit word marks dirty. Bits 1–63 hold the generation.
Generation zero is reserved for initialization. Reconstruction publishes a
dirty word, writes the validated disk mappings and header around the commit
word, and publishes generation one only after reconstruction succeeds. A
later fenced owner can retry interrupted initialization.

The writer checks byte ranges, overlap, and generation capacity before
publication. A sequentially consistent dirty store and fence orders
subsequent prepared writes to coherent shared memory. A release store
publishes the next clean generation. The next owner reads the word with
acquire after taking the exclusive G3 fence. Publication performs no SSD I/O.
Rejected updates and generation exhaustion preserve committed bytes. A live
Agent operation must also reserve capacity for each required cleanup
transition.

Rebuild process-local key and allocation indexes, free-space tracking, and
eviction state from validated records and reconciled disk authority. Reader
leases, locks, notifications, native handles, and pointers are process-local
and have no persisted fields.

A clean shared image is validated against its assignment and actual disk
authority. The selected snapshot's encoded bytes and checksum are checked
without decoding the snapshot body. A missing, dirty, or safely unusable image
is reconstructed from the selected validated disk snapshot. A valid assignment
mismatch or invalid selected authority fails closed.

Physical authority slots can be reused, so the authority mask is a conservative
hint. Recovered extents remain allocated until the selected authority has been
validated and older authority retired. Extents still protected by a later
removal remain quarantined until a checkpoint includes that removal. The clean
shared view is conservatively treated as pending after attachment: even an
unchanged reattached image receives a checkpoint on clean close. Within one
owner, a clean close after a successful unchanged checkpoint skips snapshot
work.
