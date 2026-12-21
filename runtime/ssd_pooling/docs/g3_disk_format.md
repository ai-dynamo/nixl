# G3 on-disk format

The G3 device format is two snapshot regions with compressed or raw snapshots,
specified byte for byte in
[g3_compressed_snapshot_protocol.md](g3_compressed_snapshot_protocol.md)
(offsets, authority rules, reset protocol and crash table). The magic is
`NIXLG3F2` and the version is 2.

Each snapshot is either Zstandard-compressed or raw. Its body is
written before separately updating the commit and retirement authority blocks. Recovery requires both
authority blocks to validate and never falls back to an older image if the
selected image is corrupt. Once the new authority is durable and the previous
authority is retired, reader-drained excluded extents may be reused.

Invalid, incompatible or foreign headers are rejected. Explicit Discard writes a reset marker; the
next open completes an empty reset. A crash can lose changes after the last
committed snapshot, including allowing deleted keys to reappear when their old
extents have not been reused.

Integers are little endian; in-memory structs are never written directly.
Allocation units are positive multiples of 4096 bytes; the default is 65536
bytes. Metadata and padding are excluded from allocator capacity.

## Object record

A snapshot body is a sequence of 576-byte records in allocation-ID order; the
record count is in the snapshot header.

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 8 | Nonzero allocation ID |
| 8 | 8 | First data unit |
| 16 | 8 | Unit count |
| 24 | 8 | Logical payload bytes |
| 32 | 2 | Namespace length |
| 34 | 2 | Key length |
| 40 | 4 | CRC32C |
| 64 | 256 | Namespace bytes, zero-padded |
| 320 | 256 | Key bytes, zero-padded |

Other bytes are reserved and zero. The checksum covers the complete record with
the checksum field zeroed. Keys are exact length-prefixed ASCII bytes, including
embedded NUL, with length 1..256 (subject to the configured key limit). Namespaces
are 0..256 bytes matching `[A-Za-z0-9,.:_-]*`. Identity is the pair
(namespace, key), not a hash.

Payload starts at `D + firstUnit * unitBytes` (D is the payload offset in the device header). The unit count is the
logical size rounded up to whole units. Bytes after the logical size are
unspecified: buffered stores write exactly the value, direct I/O stores write
the caller's 4096-byte padding. Loads never return them as value bytes. There
is no payload checksum.
