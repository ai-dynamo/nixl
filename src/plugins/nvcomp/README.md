<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVCOMP backend

NVCOMP performs lossless ANS compression and decompression between CUDA VRAM buffers on the
same device. Use the local agent name as the transfer target and select NVCOMP explicitly via
`opts.backends` to transform the data. For ordinary unhinted direct and prepared copies, the core
skips transforming backends even when the buffers are registered with both NVCOMP and a transport.

## Dependencies

- A CUDA toolkit with `cudaStreamGetDevice` and the driver green-context API.
- nvCOMP 6.1 or later with ANS compaction, stream-specific batched ANS workspace sizing,
  and FP8 support.

The `nixl-cu13` wheel loads the CUDA 13 nvCOMP runtime from a separate installation. Make
`libnvcomp.so.6` visible to the dynamic loader and verify the installed runtime version.
The shared-library name encodes only the major version.

## Build and installation

Meson enables the shared plugin when its dependencies are available. To require NVCOMP and
select a specific nvCOMP installation, run the following commands from the repository root.

```bash
meson setup build -Denable_plugins=NVCOMP -Dnvcomp_path=/path/to/nvcomp
meson compile -C build
meson install -C build
```

Use `-Ddisable_plugins=NVCOMP` to exclude it. NIXL discovers the installed `libplugin_NVCOMP.so`
in its plugin directory. Set `NIXL_PLUGIN_DIR` if using a separate plugin directory.

The engine tests can run on a shared GPU. The separate device-wide memory leak check needs an
exclusive GPU allocation. Run it in that allocation with
`NIXL_NVCOMP_TEST_EXCLUSIVE_GPU=1 meson test -C build nvcomp_engine_leak`.

## API reference

Use [`nixlAgent`](../../api/cpp/nixl.h) to discover and create the backend, then register VRAM
and prepare transfers with that backend's handle.

Call `getPluginParams("NVCOMP", mems, params)` before creating the backend to query supported
options and values. Call `getBackendParams(handle, mems, params)` to query the configured backend.
Both advertise `VRAM_SEG`, the `cuda_stream` init option, `supported_compression_algorithms=ANS`,
`supported_ops=compress_lossless,decompress_lossless`, and the comma-separated
`supported_data_types` values `CHAR,UCHAR,FLOAT16,FLOAT8_E4M3,FLOAT32`.
Codec capabilities and requirements are read-only. Both maps report `alignment_bytes` and
`granularity_bytes` as decimal byte counts.
Each scalar is the largest respective requirement across supported dtypes. For a dtype with a
different requirement, its exact value is reported as `alignment_bytes.<dtype>` or
`granularity_bytes.<dtype>`. Use the scalar when that dtype has no override.

The instance reports its effective stream as a decimal integer. Pass the map from
`getPluginParams` directly to `createBackend`, or set its `cuda_stream` entry first.

Omit `cuda_stream` or pass an empty value to create an owned nonblocking stream on the current
device. To borrow a stream, pass `std::to_string(reinterpret_cast<uintptr_t>(stream))` and keep it
alive through backend destruction. Decimal `0` borrows the current device's shared legacy default
stream (`cudaStreamLegacy`) and is reported as `0`. NVCOMP uses a single stream per backend instance.
Use a shared stream handle and a thread-safe agent configuration to post and poll distinct
requests from different host threads. Register device memory from the stream's device.

## Transfer options and lifetimes

Select NVCOMP explicitly with its backend handle in the request's backend hints.
Prepared lists can discover NVCOMP without hints and be reused for an explicit
codec request. Unhinted requests only select ordinary transports.

Use `customParam` at request preparation (`createXferReq` or `makeXferReq`). The blob consists
of case-sensitive ASCII `key=value` records separated by LF. Either key may be omitted, and
each may appear once in either order. One trailing LF is optional. The independent defaults
are `data_type=FLOAT16` and `compression_algorithm=ANS`. Malformed records, unknown keys or values,
repeated keys, whitespace within records, and embedded NULs give `NIXL_ERR_INVALID_PARAM`.
Use the request keys `data_type` and `compression_algorithm` in `customParam`. Passing either key
to `createBackend` fails backend creation.

```cpp
nixl_opt_args_t opts{};
opts.customParam = "data_type=UCHAR\ncompression_algorithm=ANS\n";
```

For native Python requests, pass the same bytes via the keyword-only `custom_param`
argument to `initialize_xfer` or `make_prepped_xfer`. For example, create a direct
loopback encode request with the registered device descriptors:

```python
request = agent.initialize_xfer(
    "WRITE",
    source_descs,
    destination_descs,
    agent.name,
    backends=["NVCOMP"],
    custom_param=b"data_type=UCHAR\ncompression_algorithm=ANS\n",
)
```

Use an empty `customParam` on every post or repost to reuse the prepared settings. Prepare a
new request to change them.

Both descriptors in a pair have the same plain byte length. Their addresses must meet the
selected dtype's alignment, and the length must be a multiple of its granularity. Use
disjoint encode operands. READs may share a physical encoding while it remains immutable and
their destinations are disjoint from it and from one another.

- `NIXL_WRITE` encodes from local VRAM to the beginning of the remote descriptor. A request
  with an empty first split, a growing first framed phase, or insufficient phase reservation
  returns `NIXL_ERR_NOT_SUPPORTED`. Each phase's reservation may use all remaining capacity.
- `NIXL_READ` decodes from the remote descriptor to local VRAM. It stops once the requested
  plain length has been restored and ignores unused trailing source bytes. An invalid frame
  fails the READ. An earlier valid phase may already have written output. A READ refused with
  `NIXL_ERR_NOT_ALLOWED` because the verification table is full leaves its output untouched.
  Progress accepted READs to completion and repost the refused handle.

There is one frame per pair delivered to the backend. With the default prepared merge policy,
adjacent pairs may be merged and produce one larger frame. To read pairs back individually or in
a different grouping than they were written, for example a subset of stored KV-cache blocks, set
`skipDescMerge = true` on both WRITE and READ.

For native C++ descriptor tracking, set `opts.trackFlags` to select successes, errors, or
both and poll with `getXferStatus(request, events)`. A successful WRITE event carries the
measured encoded extent in `xferEntryEventDataCompression::compressedSize`. READ and error
events carry no encoded size. Native transfer telemetry counts descriptor bytes. Use the
WRITE event for the encoded extent.

`NIXL_IN_PROG_WITH_ERR` reports a partial error while some work remains. Continue polling to
a terminal status before releasing the request or reusing its buffers. A valid nonzero
`trackFlags` disables merging in native `makeXferReq()` and preserves the selected pair indices.
Set `skipDescMerge` when you need independent frames on an untracked prepared request.

Keep the application buffers and any borrowed stream alive while requests are in progress.
Progress an accepted request with `getXferStatus`. If `releaseXferReq` returns
`NIXL_ERR_REPOST_ACTIVE`, finish the transfer and release the same handle. A recoverable CUDA
query error keeps the request in progress until its outstanding accesses are fenced. The backend
reports the error after completion. If polling cannot establish completion and CUDA reports a
process-fatal error, the backend terminates the process with a diagnostic. Destruction drains
active requests and terminates the process if CUDA cannot establish that their buffers are safe
to release.

## C++ loopback example

Here `src`, `encoded`, and `decoded` are disjoint CUDA device allocations on `device` with
`bytes` aligned to the selected granularity. Make `device` current before calling this function
so the owned stream is created on it. The example chooses a compressible input of at least 96 KiB.

```cpp
#include <nixl.h>
#include <stdexcept>
#include <thread>

void roundTrip(void *src, void *encoded, void *decoded, size_t bytes, uint64_t device) {
    constexpr auto name = "nvcomp-demo";
    nixlAgent agent(name, {});
    nixlBackendH *backend = nullptr;
    auto check = [](nixl_status_t status) {
        if (status != NIXL_SUCCESS) {
            throw std::runtime_error("NIXL NVCOMP transfer failed");
        }
    };
    check(agent.createBackend("NVCOMP", {}, backend));

    nixl_opt_args_t opts{};
    opts.backends = {backend};

    nixl_reg_dlist_t registrations(VRAM_SEG);
    for (const auto ptr : {src, encoded, decoded}) {
        registrations.addDesc({reinterpret_cast<uintptr_t>(ptr), bytes, device, {}});
    }
    check(agent.registerMem(registrations, &opts));

    opts.customParam = "data_type=UCHAR\ncompression_algorithm=ANS\n";
    auto transfer = [&](nixl_xfer_op_t op, void *local) {
        nixl_xfer_dlist_t local_descs(VRAM_SEG), wire_descs(VRAM_SEG);
        local_descs.addDesc({reinterpret_cast<uintptr_t>(local), bytes, device});
        wire_descs.addDesc({reinterpret_cast<uintptr_t>(encoded), bytes, device});
        nixlXferReqH *request = nullptr;
        check(agent.createXferReq(op, local_descs, wire_descs, name, request, &opts));
        auto status = agent.postXferReq(request);
        while (status == NIXL_IN_PROG) {
            std::this_thread::yield();
            status = agent.getXferStatus(request);
        }
        check(agent.releaseXferReq(request));
        check(status);
    };
    transfer(NIXL_WRITE, src);
    transfer(NIXL_READ, decoded);
    check(agent.deregisterMem(registrations, &opts));
}
```

## Frame format

A frame contains 16-byte-aligned phases. Each phase has a 32-byte little-endian header with
the magic `NXNV`, a 16-bit version `1`, a 16-bit action (`0` for COMPRESS or `1` for COPY),
and 64-bit fields for the payload bytes, decoded bytes, and chunk count. COMPRESS follows the
header with all 64-bit offsets relative to the payload, all 64-bit compressed chunk sizes,
and the packed ANS payload. COPY has zero chunks and stores the literal bytes after the
header. Compacted ANS frames require nvCOMP 6.1 or later on the decoder, including when
reading previously stored frames.
