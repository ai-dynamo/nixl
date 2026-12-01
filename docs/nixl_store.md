<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NIXL Store

NIXL Store gives applications a shared, distributed key-value store that uses
NIXL for data transfers. It adds keys, commit-gated visibility and
reference-based reclamation to registered memory. Applications can use it for
RL experience transfer and secondary-tier KV-cache pool management.

Producers and consumers can run in different processes and on different nodes.
A shared, pre-registered pool lets applications use the node's capacity without
allocating and registering a private store for each process. Applications
identify objects by namespace and key through a Rust or Python API.

NIXL Store owns keys, placement, visibility and reclamation. NIXL owns memory
registration, connections and transfers. The store currently supports CPU DRAM
over UCX. SSD support is planned for a future release. Objects are staged for
application use; the store does not provide durable storage. Frameworks remain
responsible for scheduling producers and consumers and notifying them of readiness.

## Key Capabilities

- **Key-value operations** - Put, upsert, get, clear and query an object's size
  within a connector's namespace.
- **Batch operations** - Submit multiple operations and receive ordered per-item
  results.
- **Commit-gated visibility** - A write becomes visible after its transfer
  completes and the store commits it. Readers never acquire a partially
  transferred slot.
- **Atomic replacement** - Upsert publishes a new slot while existing readers
  finish with the previous value.
- **Safe reclamation** - Clear removes a binding before reclaiming memory held
  by active readers.
- **Application-controlled copy** - Use the built-in CPU copy, register a
  function or select a per-call write or read callback.
- **Rust and Python bindings** - Embed NSConnector in Rust or use the Python
  package on Linux with conventional CPython 3.10 through 3.14.

## Components

| Component | Responsibility |
| --- | --- |
| Manager | Owns key bindings, placement, slot states, reference counts and the peer catalog. It handles metadata only. |
| NSClient | Owns the node's registered memory, NIXL agent and transfer progress. It runs as a sidecar shared by application processes. |
| NSConnector | Provides the application API, reaches the local NSClient over a Unix socket and performs application-buffer copies. |

Payload bytes move through NSClient staging and NIXL between nodes; they never
pass through the Manager. Applications do not register store memory or count
remote readers themselves.

Values must currently fit the largest staging slot. Adding storage does not
increase that limit. Future versions will support direct transfers from
application-owned registered memory and streaming through bounded staging memory.
An embedded NSClient is also planned.

## Further Reading

The [implementation branch](https://github.com/ai-dynamo/nixl/tree/implementation/nixl-store/runtime/store) contains the Store source and standalone Cargo workspace.
See the [Store technical documentation](https://github.com/ai-dynamo/nixl/tree/implementation/nixl-store/runtime/store/docs) for component
contracts, implementation details and validation:

- [Python bindings](https://github.com/ai-dynamo/nixl/blob/implementation/nixl-store/runtime/store/docs/python-bindings.md) - Installation,
  examples, buffers, callbacks, batches and validation coverage.
- [Rust NSConnector](https://github.com/ai-dynamo/nixl/blob/implementation/nixl-store/runtime/store/docs/nsconnector-readme.md) - Application
  API and connector responsibilities.
- [Connector operations](https://github.com/ai-dynamo/nixl/blob/implementation/nixl-store/runtime/store/docs/nsconnector-operations.md) -
  Operation execution and completion.
- [NSClient core](https://github.com/ai-dynamo/nixl/blob/implementation/nixl-store/runtime/store/docs/nsclient-core-readme.md) - Node runtime
  and memory ownership.
- [Transfer orchestration](https://github.com/ai-dynamo/nixl/blob/implementation/nixl-store/runtime/store/docs/nsclient-transfer-orchestration.md) -
  Coordination of store operations and NIXL transfers.
- [Manager RPC](https://github.com/ai-dynamo/nixl/blob/implementation/nixl-store/runtime/store/docs/manager-rpc-readme.md) - Control-plane
  communication.

For walkthroughs, see the [Store Quick Start](../fern/docs/pages/user-guide/nixl-store/quick-start.md),
[Architecture](../fern/docs/pages/user-guide/nixl-store/architecture.md) and
[Developer Guide](../fern/docs/pages/development/nixl-store.md).
