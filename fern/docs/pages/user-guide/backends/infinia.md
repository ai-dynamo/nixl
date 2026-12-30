---
title: INFINIA
description: DDN INFINIA backend for asynchronous transfers between DRAM or VRAM and object storage.
---

## Overview

The INFINIA backend connects NIXL to DDN INFINIA object storage. It uses the INFINIA Client and its C++20 coroutine-based asynchronous API to read and write objects directly from registered host or GPU memory.

| Property | Value |
|----------|-------|
| **Transfer Types** | DRAM ↔ Object, VRAM ↔ Object |
| **Technology** | DDN INFINIA Client and Async libraries |
| **Best For** | Checkpoints and other large-object workflows on DDN INFINIA |

## Installation
The backend requires a DDN INFINIA SDK (version 2.5 or later) installation.

Configure NIXL with the path to the INFINIA installation:

```bash
meson setup build -Dinfinia_path=/path/to/infinia
meson compile -C build
```

The path must contain `lib/` and `include/` directories.

## Configuration

Create the backend with parameters passed to `createBackend("INFINIA", params)`:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `cluster` | INFINIA cluster name | `cluster1` |
| `tenant` | Tenant name | `red` |
| `subtenant` | Subtenant name | `red` |
| `dataset` | Dataset name | `nixl` |
| `sthreads` | Number of service threads | `8` |
| `num_buffers` | Number of operation buffers | `512` |
| `num_ring_entries` | Number of ring entries | `512` |
| `coremasks` | CPU affinity mask | `0x2` |
| `use_dmabuf` | Use DMA-BUF for GPU memory registration | `true` |
| `key_metadata` | OBJ keys (`metaInfo`) contain metadata information, handled by the INFINIA client library. Requires Infinia SDK 2.6+. | `false` |
| `key_format` | Where the model and the cache salt are in a key, for example `<model>/<cache_salt>/<*>`. Only with `tenants`; empty leaves the choice to the INFINIA client library. | Empty |
| `tenants` | Tenants and subtenants to serve in multi-tenant mode: `tenant/subtenant[:dataset,dataset]` entries separated by `;`. Cannot be combined with `tenant`, `subtenant` or `dataset`. Requires Infinia SDK 2.6+. | Empty (single tenant) |
| `max_retries` | Maximum retries for failed operations | Library default |
| `batch_size` | Async operations per batch | Library default |
| `batch_execution_mode` | RED BatchTask execution mode: `per_operation` or `cache_batch`. Requires Infinia SDK 2.6+; on 2.5 the option is ignored and batch requests run in `per_operation`. | `per_operation` |

The `RED_CLUSTER`, `RED_TENANT`, and `RED_DATASET` environment variables override backend parameters. `RED_TENANT` may include a subtenant as `tenant/subtenant`.

```cpp
nixl_b_params_t params = {
    {"cluster", "mycluster"},
    {"tenant", "mytenant"},
    {"subtenant", "mysubtenant"},
    {"dataset", "mydataset"},
};
agent.createBackend("INFINIA", params);
```

### Multi-tenant mode

Set `tenants` to serve several tenants and subtenants from one backend, for example `tenant1/sub1:ds1;tenant2/sub2:ds2,ds3`. A non-empty value turns the mode on. It cannot be combined with the `tenant`, `subtenant` or `dataset` parameters, and a value that is not valid fails start-up. The plugin passes request keys on unchanged and the INFINIA client library routes each key to its subtenant, so a key that belongs to none of the listed subtenants fails. Each subtenant needs its own client configuration; for an existing single-tenant setup run `redcli client setup --copy-to-multitenant`. The mode requires Infinia SDK 2.6+.

Alternatively, use NIXL's common TOML configuration by pointing `NIXL_CONFIG_FILE` at a file such as:

```toml
RED_CLUSTER = "mycluster"
RED_TENANT = "mytenant/mysubtenant"
RED_DATASET = "mydataset"

[infinia]
sthreads = 8
num_buffers = 512
num_ring_entries = 512
coremasks = "0x2"
```

```bash
export NIXL_CONFIG_FILE=/path/to/nixl-infinia.toml
```

Values in the `[infinia]` table apply only to settings not passed as backend parameters.

## Memory Registration

Register local buffers as `DRAM_SEG` or `VRAM_SEG`. Register the remote object as `OBJ_SEG`; its descriptor `metaInfo` is used as the object key. If `metaInfo` is empty, the backend uses the object descriptor's device ID as the key.

Transfers are asynchronous. Poll them with `checkXfer`, and release completed request handles with `releaseReqH`.
