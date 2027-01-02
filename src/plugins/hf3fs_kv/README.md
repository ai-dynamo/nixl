# HF3FS_KV

## Overview

`HF3FS_KV` supports batched lookups and whole-block transfers between host
memory (`DRAM_SEG`) and a native 3FS KVCache table (`OBJ_SEG`) without a FUSE
mount. For file I/O, use [HF3FS](../hf3fs/README.md).

## Dependencies

- NIXL's C++20 dependencies, including Taskflow.
- The [3FS vnext KVCache SDK](https://github.com/deepseek-ai/3FS/tree/vnext/src/client/kvcache/lib)
  built for the same architecture and C++ ABI. In 3FS, build `hf3fs_kvcache_shared`
  and run `tools/collect-kvcache-libs.sh <3fs-build-dir>`.
- For cluster I/O, use the non-NUMA executor, RDMA devices and drivers,
  a local launcher file and a table in the cluster's `KVCACHE` configuration.

## Build Instructions

Use the absolute SDK path containing `include/KvCacheLib.h` and `lib/libhf3fs_kvcache.so`.

```sh
export SDK=/opt/3fs/kvcache-libs
export LD_LIBRARY_PATH="$SDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
meson setup build --buildtype=debug -Denable_plugins=HF3FS_KV -Dhf3fs_kv_path="$SDK"
meson compile -C build
meson test -C build hf3fs_kv --print-errorlogs
```

Debug builds with GTest and GMock include in-memory tests. Add `-Dstatic_plugins=HF3FS_KV`
for static linking. Automatic discovery skips the plugin if the SDK is missing.
To exclude it explicitly, replace the enable list with `-Ddisable_plugins=HF3FS_KV`.

## API Reference

Pass these strings to `nixlAgent::createBackend`. Use one `nixlHf3fsKvEngine`
per process and avoid other SDK clients because shutdown stops shared services.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `launcher_path` | Required | Local launcher file |
| `table` | Required | KVCache table name |
| `mem_config` | `dram` | Host memory mode (`dram`, `dram_zc`, `auto`) |
| `max_blob_bytes` | 4194304 | Maximum payload per block in bytes |
| `slot_bytes` | 6291456 | Bytes per block including erasure coding (EC) parity |
| `batch_size` | 8 | Maximum blocks per SDK read or write |
| `thread_count` | 1 | Worker threads for blocking SDK calls |

- **Lookup** — Put the full, nonempty binary key in `metaInfo`. Each key is an independent
  root at depth zero. `queryMem` returns results in input order and `std::nullopt` for misses.
  Other SDK errors fail the call.
- **Registration** — Register each object at offset zero with a distinct local `devId` and
  its full length (zero if unspecified). The table and key identify the stored object.
- **Transfer** — Pass DRAM first, objects second and the local agent name to `createXferReq`.
  Each pair must have matching nonzero lengths and cover a whole block. After `postXferReq`,
  poll `getXferStatus` while it returns `NIXL_IN_PROG`. Call `releaseXferReq` before freeing
  or deregistering buffers. If any block fails, the transfer fails without rollback.

### Host memory modes

- `dram` allocates a reusable staging buffer of `batch_size × slot_bytes` per worker on first
  use. Failed or wrong-length reads leave that block's destination unchanged. Size slots
  for the largest payload plus parity. RS(4,2) needs 6 MiB for 4 MiB of data.
- `dram_zc` uses registered host memory directly for RDMA. Registration or preparation fails
  if a block cannot use direct I/O. One registration can cover multiple blocks.
- `auto` uses staging when `slot_bytes > max_blob_bytes`. Otherwise it tries direct I/O
  and falls back to staging on registration or slicing failures. It never retries failed I/O.

Use direct I/O only for chain-replicated tables without EC. The plugin cannot detect the
table's coding policy. Set `max_blob_bytes` and `slot_bytes` to the largest block size.
Smaller whole blocks can share the same batch. The SDK reads the stored length, so discard
the destination after a failed direct read, including a length mismatch.

## Example Usage

Query a key without registering buffers.

```cpp
#include <nixl.h>
#include <iostream>
#include <vector>

int main() {
    nixlAgent agent("reader", nixlAgentConfig{});
    nixlBackendH *backend = nullptr;
    nixl_b_params_t params{{"launcher_path", "/etc/3fs/kvcache_launcher.toml"},
                           {"table", "kv_demo"}};
    if (agent.createBackend("HF3FS_KV", params, backend) != NIXL_SUCCESS)
        return 1;
    nixl_opt_args_t opts;
    opts.backends = {backend};
    nixl_reg_dlist_t keys(OBJ_SEG);
    keys.addDesc(nixlBlobDesc(0, 0, 17, "model-r3/rank0/prefix-42"));
    std::vector<nixl_query_resp_t> results;
    if (agent.queryMem(keys, results, &opts) != NIXL_SUCCESS)
        return 1;
    std::cout << (results.at(0) ? "hit" : "miss") << '\n';
}
```

The [agent test](../../../test/unit/plugins/hf3fs_kv/nixl_hf3fs_kv_test.cpp)
writes and verifies five 64 KiB blocks. Use a dedicated table and an unused
prefix. The keys persist after the test. For a chain-replicated table with
64 KiB blocks, append `dram`, `auto` or `dram_zc` to use 64 KiB slots.

```sh
NIXL_PLUGIN_DIR="$PWD/build/src/plugins/hf3fs_kv" \
  build/test/unit/plugins/hf3fs_kv/nixl_hf3fs_kv_test \
  /etc/3fs/kvcache_launcher.toml kv_demo "nixl-test-$(date +%s)"
```
