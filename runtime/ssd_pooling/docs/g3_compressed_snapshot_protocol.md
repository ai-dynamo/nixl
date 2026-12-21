# G3 compressed-snapshot protocol

This document is the byte-level contract of the G3 on-disk format (version 2)
and its persistence protocol.

## Geometry and representation

All integers are unsigned little endian; reserved bytes are zero and checked.
All offsets, lengths and calculations use checked arithmetic. The alignment A
is 4096 bytes. With U payload allocation units, a canonical record is the
576-byte object record, including its CRC and validation rules, described in
[g3_disk_format.md](g3_disk_format.md#object-record).
Let R = round_up(4096 + 576*U, A). Choose the largest positive U such that
D = round_up(12288 + 2*R, unit_bytes), and D + U*unit_bytes <= capacity.
The configured size and key validation also applies. The raw fallback
fits every region; a compressed result is used only if it is shorter than raw.
The codec is Zstandard frame format, version 1, level 1; codec 0 denotes raw
and codec 1 denotes Zstandard. A decoder rejects unknown codecs, extra frames,
trailing frame data, output beyond the declared length and output other than
exactly 576*count bytes. A frame must not require a dictionary or advertise a
window above 8 MiB. The encoder uses a 1 MiB maximum window.

| Offset | Size | Contents |
| --- | ---: | --- |
| 0 | 4096 | Device header |
| 4096 | 4096 | Authority slot 0 |
| 8192 | 4096 | Authority slot 1 |
| 12288 | R | Snapshot region 0 |
| 12288 + R | R | Snapshot region 1 |
| 12288 + 2*R | D - (12288 + 2*R) | Unused alignment padding |
| D | U * unit_bytes | Payload units |

For 131072 bytes with 65536-byte units, U=1, R=8192 and D=65536.
For 1 TiB with 65536-byte units, U=16487398, R=9496748032 and
D=18993512448. With 4096-byte units, one unit requires 32768 bytes (two
8192-byte snapshot regions, three header blocks and one payload unit).

The 4096-byte device header uses magic `NIXLG3F2` at 0 (8 bytes), version 2
at 8 (u32), header size at 12 (u32), incarnation at 16 (16 bytes), state at
32 (u32: 1 RESET, 2 ACTIVE), capacity at 40 (u64), unit size at 48 (u64),
minimum object bytes at 56 (u64), reserved at 64 (u64, zero), key limit at 72 (u32),
namespace limit 256 at 76 (u32), record size 576 at 80 (u32), U at 88 (u64),
R at 96 (u64), D at 104 (u64), and CRC32C at 112 (u32). The CRC covers
the complete block with the CRC field zero. All other bytes are zero.

Each authority block has magic `G3AUTH02` at 0 (8 bytes), version 2 at 8
(u32), block size 4096 at 12 (u32), incarnation at 16 (16 bytes), authority
sequence at 32 (u64), snapshot generation at 40 (u64), region number at 48
(u32), snapshot-header CRC at 52 (u32), and block CRC32C at 56 (u32).
The block CRC covers the entire block with that field zero. All other bytes
are zero. Sequences and generations start at 1, never wrap, and exhaustion
fails closed before any new persistent write; device identity is separate
from both counters. Reserve two authority sequence numbers and one generation
number before writing the replacement body. Mutation cutoff sequences also never
wrap; reject a new mutation before changing index state if its sequence is
exhausted. Reopen starts mutation sequencing after the recovered cutoff. The two valid initial authorities have sequences 1 and 2,
both referencing generation 1 in region 0.

Each region starts with a 4096-byte snapshot header: magic `G3SNAP02` at 0
(8 bytes), version 2 at 8 (u32), size 4096 at 12 (u32), incarnation at 16
(16 bytes), generation at 32 (u64), cutoff mutation sequence at 40 (u64),
record count at 48 (u64), codec at 56 (u32), codec version 1 at 60 (u32),
encoded length at 64 (u64), decoded length at 72 (u64), encoded-body CRC32C
at 80 (u32), decoded-body CRC32C at 84 (u32), header CRC32C at 88 (u32),
and zero reserved bytes. The header CRC covers the entire header with its own
field zero. The encoded byte stream follows at offset 4096, padded with zero
bytes to A. Write the body in aligned chunks, padding only its final block; write the
4096-byte snapshot header last. Total body and header bytes equal
round_up(4096 + encoded_length, A); old tail bytes are ignored and never cleared. Empty raw data is valid. Count <= U,
decoded length = count*576 and encoded length <= U*576. The authority's
snapshot-header CRC must equal the selected snapshot's header CRC. Recovery
validates the entire selected header and body, all records, unique identities
and allocation IDs, non-overlapping in-range extents and allocator rebuild
before exposing any record. CRC detects accidental corruption; it is not an
authentication mechanism.

## Authority and persistence

Devices are not opened with `O_SYNC`. Every "durable" below is provided by an
`fdatasync` after the write, and by one after the captured view's payload before its
body is written (see
[g3_contract.md](g3_contract.md#device-open-flags-and-durability)).

A successful native transfer means that the NIXL backends (buffered and direct I/O)
have completed the kernel write; a following `fdatasync` then makes it durable.
Writes are submitted through the NIXL POSIX plugin
(`src/plugins/posix/{linux_aio,io_uring,posix_aio}_io_queue.cpp`), which opens
files via `src/utils/file/file_path_mode.cpp` and completes short writes and
errors before reporting a terminal status. All payload writes of a captured batch
must be durable before the batch becomes eligible for a snapshot.
Each following write is submitted only after the previous write is durable; each failed or cancelled request is treated as uncertain, and
its buffer and native registration remain alive through native retirement.
No checksum or ordering scheme can detect a complete, undetected rollback of a
previously durable block; the protocol assumes the storage device honors the
persistence boundary and does not return an earlier valid block as current.

Both authority blocks must validate, have the same incarnation and have
distinct sequences. Recovery selects the higher sequence without consulting a
lower one if the selected snapshot is corrupt: return an error. A malformed
or unreadable authority block also causes an error, even if the other block is
valid. This fail-closed rule prevents a damaged latest authority from silently
reviving an obsolete snapshot after payload reuse. It intentionally sacrifices
availability after a torn authority write.

Starting with both authorities pointing to A, capture a committed view at S,
protect every extent in that view, write the used body of inactive region B in aligned chunks, wait for each
chunk, then write its header and wait for durable completion. Commit B by rewriting the
lower-sequence authority with the next sequence and B's generation and header
CRC. Once that write is durable B is selected, but A remains protected.
Retire A by rewriting the other authority, with the next sequence, to refer to
B. Only after retirement is durably complete can removed extents excluded by B
be released, and then only after their readers and all publishable snapshot
views have drained. A later snapshot never overwrites a region referenced by
an authority. Serialize these operations per device; no device-wide ordering is
required across different devices.

On an uncertain authority write, do not infer success from a returned error or
release quarantine. Retrying may write the same intended block and sequence;
the operation owns its state and buffers until native completion. If the
outcome cannot be resolved, stop publication and report an error; reopen may
also fail closed. If a body write fails, A remains authoritative, but retain
protection until the failed transfer is retired. Mutation after S remains dirty,
including deletion that overlaps an earlier capture. Store batch publication
and its mutation sequence advance are indivisible on the Agent thread; pending,
failed, cancelled and duplicate/no-op stores do not dirty the index.

Capture must yield in bounded work units without a mutable index borrow across
awaits. A versioned ordered traversal keyed by stable allocation ID can retain
removed versions while a view is active; each captured version is selected by
its birth/death sequence relative to S. Capture processes at most 256 records per Agent turn and yields between chunks.
The compressor works on immutable owned chunks, not Agent `Rc`/`RefCell` state.
At most one capture per device is publishable. Stream records in stable allocation
ID order through the codec into 1 MiB aligned native buffers. If compressed
output reaches the raw size, stop before any chunk could exceed raw capacity
and replay the same protected view as raw into the inactive body, then write its
header last. The abandoned compressed prefix adds host writes. The region has enough space for
that fallback. Incremental CRCs cover the exact encoded and decoded bytes.

The configurable per-device transient snapshot budget defaults to 64 MiB,
including codec state (1 MiB encoder window; decoder accepts at most 8 MiB),
immutable chunks, native buffers,
and versions retained solely for an active view. Reserve the fixed codec and
I/O working set first so retained mutations cannot starve capture completion.
Reserve before allocating;
release only when the corresponding worker or native transfer has retired.
This does not cap the resident index or object count. Under version-retention
pressure, wait for the active capture to finish before admitting a mutation that
would exceed the transient budget; do not hold mutable index borrows while
waiting, and never wait for capture while holding a removal scope that capture
needs to complete. Snapshot and removal ownership survives cancellation. Failed
publication retains quarantine and can be retried without losing the old view.
Recovery incrementally validates lengths and checksums and reconstructs into
the ordinary resident index, using bounded transient buffers; it rejects bad
records, duplicate identities and IDs, overlapping extents, and excess output
before publishing any recovered state. Allocation failure is an error. The
resident index and allocator naturally scale with object count and are not
charged to the transient snapshot budget.

## Crash boundaries

| Boundary interrupted or result uncertain | Recovery choice | Release excluded extents? |
| --- | --- | --- |
| Before or during B body write | A, provided both authorities remain valid; otherwise error | No |
| B body durable, before commit | A | No |
| Commit authority in progress | A or B if both blocks validate; otherwise error | No |
| Commit durable, before retirement | B; corrupt B is an error | No |
| Retirement in progress or uncertain | B if both validate; otherwise error | No |
| Retirement durable | B; corrupt B or either authority is an error | Yes, after reader/view drain |
| Reuse after retirement | B or error, never A | Already allowed |
| Later inactive body write tears | B or error; never the overwritten old region | Only extents already eligible |
| Later authority write tears | Highest valid authority if both blocks validate; otherwise error | No new release until resolved |
| Reset header write tears | Valid old header, valid RESET, or error; no new payload reuse has occurred | No |
| RESET durable, initial body/authorities interrupted | Resume reset under the same incarnation or error | No |
| ACTIVE header write interrupted | RESET resumes, ACTIVE validates authorities, or error | No until initialization completes |
| Discard reset marker uncertain | Retry or error; no reuse while outcome is unknown | No |

A reset (`clean_start`, or Discard) writes a fresh incarnation in a durable RESET header
before touching any authority, body or payload; on restart RESET is idempotently
completed using that incarnation.
Write the empty generation-1 region and both initial authority blocks, then
write ACTIVE last. A torn invalid header is rejected, not guessed. Foreign,
unsupported, corrupt or incompatible headers are rejected. Reset does not
clear payload or unused region tails. Explicit Discard uses the same durable
RESET marker and completes an empty incarnation before reopening; it does not
mean crash recovery of the most recent checkpoint.

## Scheduling and removal

The routine interval defaults to 600 seconds from the last successful
publication or initial eligibility, not from the latest mutation. Clean
indices write nothing. A successful logical delete or complete reclamation
operation forces one publication after its last removal; partial successful
removals must also finalize. Hidden, reader-drained extents remain quarantined
until a sufficient cutoff is committed and old authority retired. Public free
capacity counts only allocatable units; a reclamation operation separately
counts its own eligible projected release, including fragmentation constraints.
A failure reports no false reclaimed capacity and keeps quarantine for retry.
Capacity pressure may await the forced publication; normal loads and stores do
not await routine persistence. Failure retries start after 1 second and double to a maximum of 60 seconds;
they never clear
dirty state on failure and never release uncertain allocations. One per-device
publication coalesces triggers; a later cutoff is required for overlapping
removals. Close stops admission and scheduling, drains operations and removal
scopes, joins in-flight publication, and publishes remaining dirty state. A
clean unchanged close need not write. Timers do not own perpetual busy tokens.
Public `checkpoint()` requests publication on every local device and waits for
all devices to finish. Each device captures its own cutoff. Stores still in
progress may be absent. A failed device causes the call to return an error.

At the default cadence a continuously dirty device produces approximately
144 routine snapshots per day. If the aligned used image is M bytes, each
successful publication additionally writes two 4096-byte authority blocks:
approximately `144 * (M + 8192)` host request bytes per day, plus forced
publications, retries, initialization and close. Reserved capacity is not bytes
written; host writes are not NAND writes.

## Native transfer failures

Success and error from NIXL's transfer status both mean that native I/O has
finished and its buffers can be released. Snapshot publication still depends on
successful durable writes. A failed body write leaves the candidate image
unpublished. If a commit or retirement write fails, the exact authority write
remains pending and is retried before any newer authority can be published.
Extents remain quarantined until the old authority is retired.
