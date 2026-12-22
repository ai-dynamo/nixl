# NIXL operations runtime

The `nixl_operations` library wraps an application-owned `nixlAgent`. The
`nixl-cu13` wheel includes the library and bindings. Import the Python API
with `from nixl import nixl_operations_agent`. For a source build, enable the
library with `-Dbuild_nixl_operations=true`. In C++, include
`nixl_operations_agent.h` and link `nixl_operations`.

Create the transports and any codecs on the core agent before attaching the
operations agent. Pass the core agent and a map from codec type to local
handle. An empty codec map supports plain READ and WRITE. The core agent
selects the transport. Registration and metadata exchange also use the core
agent. Attach before exchanging metadata so the operations protocol can
receive notifications. Only one operations wrapper can be attached to a core
agent at a time. The wrapper owns the callback for the reserved `_NIXLS_`
prefix for its lifetime. Keep application notifications outside this prefix
and avoid registering callbacks with a prefix that overlaps it.

Attachment requires a current CUDA device. It allocates a host or device payload
pool only when a configured codec supports that memory type; an empty codec map
requires neither payload pool. The host storage-header pool is always allocated.
The operations agent checks each configured codec's registration on the payload
pools it supports. Codecs declare the `TRANSFORM` capability so native requests
select them only by explicit hint. They publish their alignment and granularity
through backend parameters.

The wrapper borrows the core agent and codec handles. Release requests and
prepared lists before destroying the wrapper, then destroy the core agent.
Each request can be posted once. A second post returns `NIXL_ERR_REPOST_ACTIVE`
during progress and `NIXL_ERR_NOT_ALLOWED` after success or failure. Reuse
prepared lists to make fresh requests.
Keep peer metadata valid from post through terminal request status. Coordinate
metadata updates and background invalidation with outstanding requests.

Set `nixlOperationsAgentConfig::useProgThread = true` to enable background
operations progress. Use a thread-safe mode on the core agent, such as
`NIXL_THREAD_SYNC_RW`, when the operations worker and application can access it
concurrently. Operations progress and transport progress are configured
independently. Enable both on a peer that must make progress while its
application is idle, or drive both from the application and call the wrapper's
`getNotifs` to progress a peer with no request of its own to poll. An active
operations worker can occupy a CPU core. It sleeps when idle.

Poll `getXferStatus` to completion before releasing a posted request. Plain
requests use the core agent's telemetry setting.

The default `nixl::ops::op_xfer_t{}` lets the core merge adjacent pairs in an untracked
plain prepared transfer. Tracked requests preserve their original pairs.
Use `nixl::ops::op_xfer_t{.skipDescMerge = true}` to preserve pairs without tracking.
For a successful plain UCX transfer, scalar `getXferStatus` returns `NIXL_SUCCESS`.
The tracked event overload returns `NIXL_ERR_NOT_SUPPORTED` because UCX does not
report indexed events.
A failed single-pair plain request appends its saved terminal error once
when error tracking is enabled. A post-time notification overrides the
creation-time notification when present, including an empty message.
Call `getNotifs` on the operations agent to poll for application notifications.

## Symmetric compressed WRITE

Attach the operations agent on both peers before exchanging metadata and
use the same build on both sides. Configure UCX on each core agent
and supply the codec handles to the operations agent. Use the operation
list `{compress, nixl::ops::op_xfer_t, decompress}`. Request creation checks every
codec step against the selected backend instance's `supported_ops`. Without an
explicit handle, it looks up `NVCOMP` for lossless and `KVTC` for lossy compression
and decompression by backend type. Configure that backend type or supply an
explicit configured handle that supports the operation.
Codec pipelines preserve the selected descriptor pairs.

Alternative codecs receive their own parameters as newline-separated
`key=value` records. Keys must be nonempty and contain neither `=` nor
newlines. Values can contain `=` and must fit in a single record.

For NVCOMP, the encoder and decoder both use VRAM. An encode failure sends
the original chunk bytes. Successful WRITEs complete after the target reports
that decoding has finished. When driving progress from the application, poll
notifications on both peers.

Set `nixlOperationsAgentConfig::captureTelemetry = true` to capture aggregate
telemetry for transformed requests, including requests that send all chunks raw.
`getXferTelemetry` reports the request status while work remains and fills the
aggregate on success. `totalBytes` counts the payload bytes moved by the transfer
step. When capture is disabled, the getter returns `NIXL_ERR_NO_TELEMETRY` and
leaves the output untouched.

If a payload send fails, the sender drains its outstanding work and
returns the transport error. The target can still be writing or decoding
earlier chunks. Destination reuse after a transport error requires
coordination outside this API.

## Symmetric compressed READ

Use the same operation list as for a symmetric WRITE. The responder
resolves the encoder against its local codec configuration and chooses a
transport for each payload WRITE, including raw fallback. The initiator
completes after receiving and decoding the payload. Compressed self-READ
returns `NIXL_ERR_NOT_SUPPORTED`. To decode a frame on the same GPU, use
the native NVCOMP backend's loopback READ.

After a decode failure, the initiator drains its local work and waits for
the responder to acknowledge that its outstanding writes have drained.
When the responder application is idle, enable both its operations and
transport progress threads.

## One-sided compressed storage

Use `{compress, nixl::ops::op_xfer_t}` to store data compressed and
`{nixl::ops::op_xfer_t, decompress}` to read it back. The initiator runs the codec and
the core agent selects the transport for storage I/O. Only the initiator
needs an operations agent. With NVCOMP, the local plaintext is in VRAM and
the compressed representation can reside in DRAM, VRAM, or a supported
file backend.

The stored extent must fit the header and all payloads at their aligned
offsets. Each descriptor's header is published after its payloads complete.
A completion notification is sent after all headers complete on WRITE or
after the result is decoded on READ. File I/O uses the core file backend.
A file completion notification uses a separate core notification route.
Configure a notification-capable transport such as UCX alongside the file
backend when requesting these notifications.

Files use a 12 KiB header and 4 KiB chunk boundaries relative to the object
start. The header stores exact encoded lengths. File transfers round encoded
lengths up to 4 KiB and use exact raw lengths. Offset and capacity do not
select the layout. Encoded file padding can contain unspecified staging
bytes. Use a common trust domain for the operations agent and its storage.
DRAM and VRAM storage use compact layout and exact payload lengths.

Destinations of distinct descriptor pairs must be disjoint within a
transformed request. Read-only source ranges may overlap.

For KVTC on GDS or GDS_MT with VRAM, Ops selects whole-block I/O automatically
when the codec supports it. No transfer flag is required. WRITE borrows packed
buffers from the codec, stores one chunk per KVTC block, and leaves the
plaintext source unchanged. READ lands each compressed chunk at the start of
its own destination block, without a payload slot. The destination ranges must
be disjoint, and the file ranges, VRAM addresses, and decoded block size must
be 4 KiB aligned. Register the VRAM
destination with both KVTC and the storage backend. As with other compressed
reads, do not consume the destination until the operation reports success or
overlap it with another in-flight transfer.
Whole-block files use header version 3: compressed blocks are independent of
the original buffer location. Regenerate cached files written with older headers.

KVTC's `decode_batch_size` backend parameter defaults to 8 and accepts 1–16.
It limits the number of ready blocks per submission; a partial batch can run
while other reads are still in flight.

If the stored extent is too small, the request completes with
`NIXL_ERR_INVALID_PARAM`. Discard a stored object after a failed WRITE
because it may contain partial payloads. Use a reader and writer of the same
version. With attachment telemetry enabled, the aggregate counts the
header and payload bytes moved, excluding alignment gaps.

After invalidating remote storage metadata, release the old remote
descriptor lists and any unposted requests made from them. Reload peer
metadata and create fresh handles for the next transfer.

## Python

With `build_nixl_operations` enabled, create a core `nixl_agent` and
initialize its transport and codec backends before attaching
`nixl_operations_agent(nixl_operations_agent_config(agent=agent))`. By
default the Python wrapper supplies initialized backends that advertise
`supported_ops`. Use the configuration's `backends` argument to select codec
names explicitly. Keep registration and metadata exchange on the core
agent. Use the wrapper for transfers and polling. Pass
`capture_telemetry=True` in the attachment configuration to collect
aggregates for requests with codec steps.

A plain prepared transfer accepts `opXfer(skip_desc_merge=True)` as its
transfer step. Set `notif_msg=b""` at post to override a creation message
with an empty notification. Omit it to keep the creation message.

To track descriptor outcomes, pass `track_flags=NIXL_XFER_TRACK_SUCCESSES`
or `NIXL_XFER_TRACK_ERRORS` at request creation and pass a list to
`check_xfer_state(request, events_out)`. Each event has an `index`,
a NIXL `status`, and a `compressed_size` in bytes when available. For
operations with codec steps, `compressed_size` sums the transferred bytes
for the pair, including raw chunks. For storage it also includes transferred
headers and padding. Skipped alignment gaps do not count.
Requests with multiple selected pairs may track successes. Setting error
tracking on those requests raises `nixlNotSupportedError` at creation.
Pending requests return `PROC` and leave the list untouched, including
while draining after a failure. Whole-request success publishes the requested
results. A failed multi-pair request raises its error and leaves the list
untouched. A single-pair request can append its requested error event before
raising. Plain transfers depend on the transport's event support.

- [Symmetric WRITE and READ with UCX and NVCOMP](../examples/operations_two_peers.py)
- [One-sided NVCOMP storage WRITE and readback](../examples/operations_storage.py)
  uses a host target by default. Pass `--memory-type vram` for a device
  target or `--memory-type file` for the GDS backend in multithreaded
  mode (`mode=mt`). Set `NIXL_GDS_TEST_DIR` to a GDS-capable filesystem.
