# NIXL operations runtime

The optional `nixl_operations` library wraps an application-owned
`nixlAgent`. Build it with `-Dbuild_nixl_operations=true`. In C++, include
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

The default `nixl::ops::op_xfer_t{}` lets the core merge adjacent pairs in a plain
prepared transfer. Set `nixl::ops::op_xfer_t{.skipDescMerge = true}` to preserve those
pairs. A post-time notification overrides the creation-time notification
when present, including an empty message. Call `getNotifs` on the operations
agent to poll for application notifications.
