# NIXL Store

NIXL Store stages objects by namespace and key in a distributed CPU memory pool.
The Manager tracks placement and visibility. Each NSClient owns its node’s
registered memory and moves data over NIXL/UCX. A follow-up implementation PR
will add the Rust and Python connectors for applications.

See the [NIXL Store RFC](https://github.com/ai-dynamo/nixl/issues/2779)
and [Dynamo proposal](https://github.com/ai-dynamo/dynamo/issues/19625)
for the lifecycle contract and use cases.
