# NIXL Store

NIXL Store stages objects by namespace and key in a distributed CPU memory pool.
The Manager tracks placement and visibility. Each NSClient owns its node’s
registered memory and moves data over NIXL/UCX. Applications use the Rust or
Python connector.

Run Store build and test commands from `runtime/store/`. The [developer guide](../../fern/docs/pages/development/nixl-store.md)
covers Linux prerequisites and building NIXL from this checkout. The
[quick start](../../fern/docs/pages/user-guide/nixl-store/quick-start.md) builds
the services and Python wheel and runs a write/read example.

See the [NIXL Store RFC](https://github.com/ai-dynamo/nixl/issues/2779)
and [Dynamo proposal](https://github.com/ai-dynamo/dynamo/issues/19625)
for the lifecycle contract and use cases.
