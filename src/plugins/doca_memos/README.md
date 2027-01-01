<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# NIXL DOCA_MEMOS Plugin

A NIXL backend plugin that provides hardware-accelerated key-value storage operations using NVIDIA's DOCA KV library (`libdoca_kv`, headers `doca_kv_dev.h`, `doca_kv_io.h`, `doca_kv_nvme_kernel_dev.h`, `doca_kv_nvme_kernel_io.h`) for BlueField devices. The NIXL backend name is **DOCA_MEMOS**; the underlying DOCA package may be renamed in the future.

## Overview

The DOCA_MEMOS plugin enables high-performance key-value operations (store, retrieve, exist) on BlueField devices through NVIDIA's DOCA framework.

## Requirements

- **DOCA SDK**: Version 4.4 or later
- **Hardware**: NVIDIA BlueField-3 DPU or newer
- **Libraries**:
  - `libdoca_kv` - DOCA Key-Value library
  - `libdoca_common` - DOCA Core library
  - `libdoca_kv` also provides the NVMe kernel device backend
  - `libb2` - Blake2 hashing used by optional string-to-128-bit key conversion
- **Hugepages**: `DRAM_SEG` buffers must be backed by hugepages. The NVMe
  kernel device hands buffers to the kernel NVMe driver by user address, and
  a value spread across 4 KiB pages can exceed the device's per-command
  segment limit. Reserve 2 MiB hugepages before starting the application,
  for example `sysctl vm.nr_hugepages=1024`, and allocate buffers with
  `mmap(MAP_HUGETLB)` as shown in the [Usage Example](#usage-example).

## Configuration

### Required Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| `device_name` | Path to the NVMe KV device | `/dev/nvme0n1` |

### Optional Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `num_tasks` | Maximum number of concurrent tasks in the DOCA task pool (clamped to `doca_kv_io_cap_get_max_tasks()`) | `8192` |
| `chunk_size` | Chunk bytes; zero selects automatic discovery. Nonzero overrides are capped by discovered limits. | `0` |
| `nguid` | 32-character hex NVMe namespace NGUID passed to `doca_kv_dev_create_attr_set_nguid()` | all zeros |
| `convert_key_to_128bit` | When `true`, non-empty `OBJ_SEG` `metaInfo` strings are converted to a 16-byte unkeyed Blake2b digest instead of being parsed as hex | `false` |

### Example Configuration

```cpp
#include "nixl.h"

// Create DOCA_MEMOS backend with required device_name
nixl_b_params_t params = {
    {"device_name", "/dev/nvme0n1"},  // Required
    {"num_tasks", "256"}               // Optional
};
agent.createBackend("DOCA_MEMOS", params);
```

For application keys longer than 16 bytes, enable string-to-128-bit conversion:

```cpp
nixl_b_params_t params = {
    {"device_name", "/dev/nvme0n1"},
    {"convert_key_to_128bit", "true"}
};
agent.createBackend("DOCA_MEMOS", params);

nixlBlobDesc remote_desc;
remote_desc.devId = 0;  // Ignored because metaInfo is non-empty
remote_desc.metaInfo = "tenant-a/model-7/checkpoints/step-000123";
agent.registerMem(remote_desc, OBJ_SEG);
```

## Supported Operations

### Memory Registration

- **DRAM_SEG**: Local system memory buffers for data transfer
- **OBJ_SEG**: Key-value pairs stored on the NVMe KV device
  - If `metaInfo` is empty, the raw bytes of `devId` (`sizeof(uint64_t)`) are used as the key. `devId == 0` is a valid key.
  - In default mode (`convert_key_to_128bit` omitted or `false`), a valid hex string of up to `2 * DOCA_MEMOS_MAX_OBJECT_KEY_LEN` (32) characters is decoded into the object key.
  - In default mode, any other `metaInfo` string is rejected.
  - In hash mode (`convert_key_to_128bit=true`), every non-empty `metaInfo` string is hashed as the exact byte string supplied by the caller. The plugin uses unkeyed Blake2b via libb2 with a 16-byte digest. Strings that look like hex are hashed, not decoded.

### Transfer Operations

- **NIXL_WRITE**: Store data to a key (DOCA STORE operation)
- **NIXL_READ**: Retrieve data from a key (DOCA RETRIEVE operation). A missing key, or a stored value whose length differs from the local buffer, fails the transfer with `NIXL_ERR_BACKEND`.

### Query Operations

- **queryMem()**: Check if a key exists by issuing a DOCA EXIST operation per descriptor

## Architecture

### DOCA Resources

The plugin manages the following DOCA resources:

- **Progress Engine (PE)**: Handles task submission and completion polling
- **NVMe Kernel KV Device (nvmeKvdev)**: Backend-specific NVMe-kernel KV device (path + NGUID configured before start)
- **Generic KV Device (kvdev)**: View of the NVMe kernel KV device through the `doca_kv_dev` API for capability queries
- **NVMe Kernel KV IO Context (kkvIo) / Generic KV IO Context (kvIo)**: Per-engine I/O context; created independently of any device, configured via `doca_kv_io_set_num_tasks()` and the per-operation `doca_kv_io_task_*_register_{completion,error}_cb()` functions before start, then bound to the device with `doca_kv_io_bind_dev()` once running
- **Context (ctx)**: DOCA context connected to the progress engine

All DOCA resources are initialized in the constructor and cleaned up in the destructor following RAII principles.

### Threading Model

The plugin selects one of two progress-engine implementations based on `enableProgTh`:

#### With Progress Thread (`enableProgTh = true`)

A dedicated background thread is the sole caller of DOCA APIs. Other threads submit transfers, cancel requests, and post queries by pushing entries into a producer queue guarded by a short-lived mutex held only for a pointer/vector swap. The progress thread drains the queue and submits tasks to DOCA outside the lock, keeping the caller-facing hot path effectively lock-free.

Tasks accepted during one scheduling pass are queued with `doca_task_submit_ex(..., DOCA_TASK_SUBMIT_FLAG_NONE)` and published with one `doca_ctx_flush_tasks()` call. Partial batches are flushed before the remaining request is queued for retry, avoiding a device submission system call per task without delaying accepted work.

#### Without Progress Thread (`enableProgTh = false`)

No background thread is created. Progress is driven by the caller inside `checkXfer()` and `queryMem()`. A single mutex serializes all DOCA calls (submission, progress polling, cancellation) so the engine remains safe under concurrent callers; callers that can tolerate a dedicated thread should prefer the threaded mode for lower contention.

### Request Handling

Each NIXL transfer or query is represented by an opaque `nixlDocaMemosBackendReqH`. The handle aggregates the status of every DOCA task it spawned: callers observe completion through `checkXfer()`, which returns `NIXL_IN_PROG` until every submitted task has reported a result, then returns either `NIXL_SUCCESS` or the first non-success status seen. Completion is published with release ordering, so the caller does not need any external locking to read it.

Failures are sticky: once any task reports a hard error, the request stays in that error state until released, even if later tasks succeed.

### Error Handling

The plugin uses fail-fast error handling for batch operations:

- **On first error**: Stops submitting new tasks immediately
- **In-flight tasks**: Waits for already-submitted tasks to complete
- **Overall status**: The entire batch operation is marked as failed
- **Rationale**: NIXL has no API to report per-task status, so partial success cannot be conveyed

## API Behavior

### registerMem()

Registers memory with the plugin. For OBJ_SEG memory the resolved key (see [Memory Registration](#memory-registration)) is stored in the returned metadata object and retrieved by `postXfer()`. No DOCA call is made.

### prepXfer()

Creates a request handle with the expected number of tasks. No DOCA operations are performed.

### postXfer()

Submits DOCA tasks for the transfer operation. In threaded mode, `postXfer()` pushes an entry onto the producer queue and returns immediately; the progress thread performs the allocation and submission. In no-thread mode, `postXfer()` holds the engine mutex and drives submission inline. If the DOCA task pool is full, the remaining descriptors are queued internally and retried — by the progress thread in threaded mode, or by the next caller-driven `checkXfer()` / `queryMem()` in no-thread mode.

If any descriptor hits a non-recoverable error during submission, no further descriptors are submitted for that request and the overall status is set to `NIXL_ERR_BACKEND` once the in-flight tasks drain.

Each task's `task_user_data` is a per-descriptor `docaMemosTaskContext` pointing back at the request handle.

### checkXfer()

Reports whether a transfer has completed. In no-thread mode it also polls the DOCA progress engine and retries any submissions that were previously queued because the task pool was full. Returns `NIXL_IN_PROG` while tasks remain outstanding, `NIXL_SUCCESS` once every task has completed without error, or the first error status observed otherwise.

### queryMem()

Synchronously checks if keys exist on the device by submitting EXIST tasks for each key and busy-polling (`std::this_thread::yield()`) until completion. Each response is set if the key exists and nullopt if it does not. If any query fails for a reason other than a missing key, `queryMem()` returns `NIXL_ERR_BACKEND`.

### releaseReqH()

Releases the request handle. If any tasks are still in flight, the handle is marked cancelled and deletion is deferred until the last callback fires. It is safe to call regardless of whether the transfer has completed.

### deregisterMem()

Releases the metadata object returned by `registerMem()`. Does not delete data from the device.

## Usage Example

```cpp
#include <sys/mman.h>
#include <cstring>
#include "nixl.h"

// Create agent
nixl_agent_config config;
config.enable_prog_thread = true;  // Enable progress thread
nixl_agent agent("kv_agent", config);

// Create DOCA KV backend
nixl_b_params_t params = {{"device_name", "/dev/nvme0n1"}};
agent.createBackend("DOCA_MEMOS", params);

// Register OBJ_SEG memory with a default-mode key: a <= 32 character hex
// string. Enable convert_key_to_128bit to use arbitrary application strings.
nixlBlobDesc remote_desc;
remote_desc.devId = 100;
remote_desc.metaInfo = "636b70745f30303031";
agent.registerMem(remote_desc, OBJ_SEG);

// DRAM_SEG buffers must be backed by hugepages. Register one 2 MiB hugepage
// and use its first 4 KiB for the write and its second 4 KiB for the read.
const size_t hugepage_len = 2 * 1024 * 1024;
void *hugepage = mmap(nullptr, hugepage_len, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
if (hugepage == MAP_FAILED) {
    // No free hugepages; raise vm.nr_hugepages
    return -1;
}
nixlBlobDesc dram_desc;
dram_desc.devId = 0;
dram_desc.baseAddr = reinterpret_cast<uint64_t>(hugepage);
dram_desc.length = hugepage_len;
agent.registerMem(dram_desc, DRAM_SEG);

char *buffer = static_cast<char *>(hugepage);
strcpy(buffer, "checkpoint data");
nixlBlobDesc local_desc;
local_desc.devId = 0;
local_desc.baseAddr = reinterpret_cast<uint64_t>(buffer);
local_desc.length = 4096;

// Create descriptor lists
auto local_dlist = agent.createDlist({local_desc}, DRAM_SEG);
auto remote_dlist = agent.createDlist({remote_desc}, OBJ_SEG);

// Write data to key
auto write_handle = agent.postXfer(NIXL_WRITE, local_dlist, remote_dlist, "kv_agent");
while (agent.checkXfer(write_handle) == NIXL_IN_PROG) {
    // Wait for completion
}
agent.releaseReqH(write_handle);

// Check if key exists
std::vector<nixl_query_resp_t> query_results;
auto query_dlist = agent.createDlist({remote_desc}, OBJ_SEG);
nixl_status_t status = agent.queryMem(query_dlist, query_results);
if (status == NIXL_SUCCESS && query_results[0].has_value()) {
    std::cout << "Key exists!" << std::endl;
}

// Read data from key
char *read_buffer = buffer + 4096;
local_desc.baseAddr = reinterpret_cast<uint64_t>(read_buffer);
local_dlist = agent.createDlist({local_desc}, DRAM_SEG);

auto read_handle = agent.postXfer(NIXL_READ, local_dlist, remote_dlist, "kv_agent");
while (agent.checkXfer(read_handle) == NIXL_IN_PROG) {
    // Wait for completion
}
agent.releaseReqH(read_handle);

// Cleanup
agent.deregisterMem(remote_desc);
agent.deregisterMem(dram_desc);
munmap(hugepage, hugepage_len);
```

## Performance Considerations

### Task Pool Size

The `num_tasks` parameter controls the DOCA task pool size:
- Larger values support more concurrent operations
- Smaller values reduce memory overhead
- Default of 8192 is suitable for most workloads
- Set based on expected maximum in-flight operations

### Progress Thread vs. Manual Polling

**Use progress thread when:**
- Running a multi-threaded application
- Submitting operations from multiple threads
- Need low-latency completions without explicit polling

**Disable progress thread when:**
- Running a single-threaded application
- Want explicit control over when I/O progresses
- Building an async runtime with custom event loop
- Minimizing thread count and lock contention

### Key Naming

- DOCA object keys are at most 16 bytes (`DOCA_MEMOS_MAX_OBJECT_KEY_LEN`).
- Leave `metaInfo` empty to use raw `devId` bytes. This is useful when the caller already has a numeric object identifier.
- In default mode, pass hex strings for explicit binary keys.
- Use `convert_key_to_128bit=true` when application object names may exceed 16 bytes or when all string keys should map to fixed-width 128-bit keys.

## Large-value chunking

The backend splits a logical READ or WRITE into contiguous NVMe-KV operations
over the registered buffer. Chunk zero keeps the resolved key K. Continuation
keys are BLAKE2b-128 digests of
`"nixl-memos-chunk-v1" || key_length_u8 || K || chunk_index_le64`.
There is no payload copy or per-object layout metadata.

- **Sizing:** Automatic sizing uses the smaller of the namespace maximum
  value length (MXVL) and `max_hw_sectors_kb` from the NVMe queue. Standard
  `/dev/ngXnY` and `/dev/nvmeXnY` names and resolvable aliases are supported.
  With no queue limit, supply an explicit transport-safe `chunk_size`. The
  backend caps explicit values by MXVL and any discovered byte limit. An MXVL
  of zero fails initialization.
- **Completion:** All physical chunks must succeed for the logical transfer to
  succeed. A missing chunk fails READ with `NIXL_ERR_BACKEND`. EXIST checks
  chunk zero only.
- **Cache layout:** Writers and readers must use the same effective chunk
  size. Use a fresh key space when changing chunk size or switching from
  unsplit large values. There is no migration, length or generation validation,
  rollback, or stale-chunk cleanup. Concurrent writes or partial failures can
  leave mixed values. A failed READ may have modified part of the buffer.
- **Key space:** The format assumes independently generated application keys.
  Continuation keys share that space. In raw key mode a caller can deliberately
  overwrite a continuation, and a subsequent READ can succeed with mixed data.

### Validate chunking

Run the `doca_memos` Meson suite in a non-release test build with compatible
DOCA KV headers and the `DOCA_MEMOS` plugin enabled. The suite uses mocks to
check byte-for-byte round trips, short tails, missing chunks, discovery and
overrides, and cancellation and request reuse in both progress modes.
The CMX mock CI run uses 1 MiB chunks for 4 MiB READ and WRITE requests.

For a live smoke test, point NIXLBench at the build's plugin and an approved
NVMe-KV namespace with fresh keys. Reserve hugepages before running:

```bash
NIXL_LOG_LEVEL=DEBUG nixlbench --backend=DOCA_MEMOS --op_type=READ \
  --doca_memos_device_name="$KV_DEVICE" --doca_memos_nguid="$NGUID" \
  --total_buffer_size=67108864 --start_block_size=16777216 --max_block_size=16777216 \
  --start_batch_size=2 --max_batch_size=2 --num_threads=1 \
  --storage_enable_direct=true --use_hugepages=true \
  --num_iter=10 --warmup_iter=1 --large_blk_iter_ftr=1 --enable_pt=false
```

Read the effective chunk size C from the initialization log. Repeat with
aligned object sizes C/2, C, 2C, 2C plus a short tail, and 3C, adjusting the
buffer to at least four times the object size for batch 2. Verify the physical
task counts with and without `--enable_pt`. At 3C and batch 2,
`--doca_memos_num_tasks=2` exercises backpressure with six physical tasks.
NIXLBench verifies completion. Use a client that compares payload bytes for
live integrity validation. Direct FIO bypasses this backend.

## Limitations

- **No notifications**: The plugin does not support NIXL's notification mechanism
- **Single progress engine**: All operations share one progress engine, which may limit scalability under extreme concurrency

## Thread Safety

- With progress thread: DOCA calls run only on the progress thread; other threads communicate through a queue guarded by a short-held mutex
- Without progress thread: no threads are created. DOCA calls are serialized by a lock held across submission, progress, and cancellation, which follows the agent's `syncMode` and is a no-op under `NIXL_THREAD_SYNC_NONE`
- Request-handle completion state uses atomic operations, allowing `checkXfer()` to poll without acquiring the engine mutex

## Troubleshooting

### "Failed to create DOCA NVMe kernel KV device"

- Verify the device path is correct (`ls /dev/nvme*`)
- Ensure the device supports KV operations (BlueField-3 or newer)
- Check device permissions

### "Failed to allocate DOCA KV task"

- Task pool is exhausted (all tasks in use)
- Increase `num_tasks` parameter
- Ensure tasks are being completed and handles released

### Timeout in queryMem

- Progress engine is not being polled (if no progress thread)
- Device is unresponsive or overloaded
- Check DOCA logs for hardware issues
